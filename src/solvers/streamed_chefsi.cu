#include "solvers/streamed_chefsi.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <utility>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "solvers/chefsi.hpp"
#include "solvers/lobpcg.hpp"

namespace ldft {
namespace {

// Keep even the byte span of an individual BLAS operand in signed 32 bits. The offset of a panel
// within X, on the other hand, regularly exceeds that range and is always calculated in i64.
constexpr int kPanelElements = INT_MAX / sizeof(c64);

int checked_tile(int npw, int nb, int tile) {
  LDFT_REQUIRE(npw > 0 && nb > 0 && nb <= npw && tile > 0, "streamed CheFSI: invalid block dimensions");
  LDFT_REQUIRE(npw <= kPanelElements && i64(nb) * nb <= kPanelElements,
               "streamed CheFSI: a single vector or the dense Ritz matrix exceeds the BLAS panel limit");
  return std::min({tile, nb, kPanelElements / npw});
}

// Form X^H X or X^H H X. A column panel of the latter costs a single H application, not one per
// row panel. Only the upper triangle is required by POTRF/HEEVD; mirror it for host dense solvers
// which copy the whole matrix. No BLAS call addresses tall blocks separated by large strides.
void project(Device& dev, Hamiltonian* ham, const c64* x, int npw, int nb, int tile, c64* a) {
  ArenaScope scope(dev.arena());
  const int width = kPanelElements / npw;
  const int step = ham ? tile : std::min(width, nb);
  c64* hx = ham ? dev.arena().alloc<c64>(i64(npw) * tile) : nullptr;
  for (int j = 0; j < nb; j += step) {
    const int nj = std::min(step, nb - j);
    const c64* rhs = x + i64(j) * npw;
    if (ham) {
      ham->apply(rhs, hx, nj);
      rhs = hx;
    }
    for (int i = 0; i < j + nj; i += width) {
      const int ni = std::min(width, j + nj - i);
      gemm_batched(dev, 'C', 'N', ni, nj, npw, c64{1, 0}, x + i64(i) * npw, npw, 0, rhs, npw, 0,
                   c64{0, 0}, a + i64(j) * nb + i, nb, 0, 1);
    }
  }
  parallel_for(dev, i64(nb) * nb, [=] __device__(i64 p) {
    const i64 i = p % nb, j = p / nb;
    if (i > j) a[p] = conj(a[i * nb + j]);
    if (i == j) a[p].im = 0.0;
  });
}

// Rows of a right multiplication/triangular solve are independent. Pack one strip across all
// bands, then overwrite only those rows of X. The BLAS leading dimension is the strip height,
// not npw_pad, even on a channel whose block is tens of GiB.
void transform(Device& dev, c64* x, int npw, int nb, int tile, const c64* a, bool triangular) {
  ArenaScope scope(dev.arena());
  const int rows = static_cast<int>(i64(npw) * tile / nb);
  c64* src = dev.arena().alloc<c64>(i64(rows) * nb);
  c64* dst = triangular ? src : dev.arena().alloc<c64>(i64(rows) * nb);
  for (int g = 0; g < npw; g += rows) {
    const int m = std::min(rows, npw - g);
    const i64 n = i64(m) * nb;
    parallel_for(dev, n, [=] __device__(i64 p) { src[p] = x[(p / m) * npw + g + p % m]; });
    if (triangular)
      trsm_right_upper_batched(dev, a, nb, nb, i64(nb) * nb, src, m, m, n, 1);
    else
      gemm_batched(dev, 'N', 'N', m, nb, nb, c64{1, 0}, src, m, 0, a, nb, 0, c64{0, 0}, dst, m, 0, 1);
    parallel_for(dev, n, [=] __device__(i64 p) { x[(p / m) * npw + g + p % m] = dst[p]; });
  }
}

// Zhou, Saad, Tiago & Chelikowsky, J. Comput. Phys. 219 (2006), 172-184: scaled Chebyshev
// filtering. Here the three recurrence vectors rotate through the input panel and two temporaries.
// A column panel can be completed in isolation because H does not mix bands.
void filter(Device& dev, Hamiltonian& ham, c64* x, int npw, int nb, int tile, int degree,
            double low, double edge, double high) {
  ArenaScope scope(dev.arena());
  const double c = (edge + high) * 0.5, e = (high - edge) * 0.5;
  const double sigma1 = e / (low - c);
  c64* u = dev.arena().alloc<c64>(i64(npw) * tile);
  c64* v = dev.arena().alloc<c64>(i64(npw) * tile);
  for (int j = 0; j < nb; j += tile) {
    const int nj = std::min(tile, nb - j);
    const i64 n = i64(npw) * nj;
    c64* start = x + i64(npw) * j;
    c64 *prev = start, *cur = u, *next = v;
    ham.apply(prev, cur, nj);
    parallel_for(dev, n, [=] __device__(i64 p) { cur[p] = (cur[p] - prev[p] * c) * (sigma1 / e); });
    double sigma = sigma1;
    for (int k = 1; k < degree; ++k) {
      const double s = 1.0 / (2.0 / sigma1 - sigma);
      const double alpha = 2.0 * s / e, beta = s * sigma;
      ham.apply(cur, next, nj);
      parallel_for(dev, n, [=] __device__(i64 p) {
        next[p] = (next[p] - cur[p] * c) * alpha - prev[p] * beta;
      });
      std::swap(prev, cur);
      std::swap(cur, next);
      sigma = s;
    }
    if (cur != start) dev.copy(start, cur, n * sizeof(c64));
  }
}

// As in resident CheFSI, estimate the degree from the worst still-unconverged wanted band. Limit
// total log amplification across the subspace: deep semicore states otherwise overwhelm the weakly
// amplified states near the Fermi level before the next QR. More sweeps replace an unsafe degree.
int filter_degree(int requested, const std::vector<double>& eps, const std::vector<double>& residual,
                  double tol, double low, double edge, double high) {
  auto gain = [&](double energy) { return std::acosh(1.0 + 2.0 * (edge - energy) / (high - edge)); };
  const double spread = gain(low);
  int degree = requested;
  if (!degree) {
    degree = Chefsi::kMinDegree;
    for (std::size_t j = 0; j < eps.size(); ++j) {
      if (residual[j] <= tol) continue;
      const double rate = gain(eps[j]);
      if (rate == 0.0 || tol == 0.0) {
        degree = Chefsi::kMaxDegree;
        break;
      }
      const double need = std::ceil(std::log(residual[j] / tol) / rate);
      degree = std::max(degree, static_cast<int>(std::min<double>(Chefsi::kMaxDegree, need)));
    }
  }
  return degree * spread <= 12.0 ? degree : std::max(2, static_cast<int>(12.0 / spread));
}

}  // namespace

std::size_t StreamedChefsi::arena_bytes(int npw, int nb, int band_tile) {
  const int tile = checked_tile(npw, nb, band_tile);
  const std::size_t column = sizeof(c64) * npw;
  // H panels, two packed row strips, and HEEVD never coexist. The four-column minimum covers
  // Lanczos (three vectors plus random_start scratch), including when tile == 1.
#if defined(LDFT_HIP)
  // dense_solver_rocm.cu::heev_complex_chunk allocates only E and info for one matrix. rocSOLVER's
  // work area comes from its rocBLAS handle outside the arena; leave headroom for it on the device.
  const std::size_t dense = sizeof(double) * nb + sizeof(int) + 2 * 255;
#else
  const std::size_t dense = heev_workspace_bound(nb, 1);
#endif
  const std::size_t work = std::max(column * std::max(2 * tile, 4), dense);
  return column * nb + sizeof(c64) * nb * nb + work + sizeof(double) * (64 * tile + 4 * nb) + 16384;
}

StreamedChefsi::StreamedChefsi(Device& dev, Hamiltonian& ham, int nband, int band_tile, int degree)
    : dev_(dev), ham_(ham), nb_(nband), npw_(ham.basis().npw_pad()), tile_(checked_tile(npw_, nb_, band_tile)),
      degree_(degree), eps_(nb_) {
  LDFT_REQUIRE(ham.nks() == 1 && !ham.has_overlap() && !ham.basis().gamma_half(),
               "streamed CheFSI needs one full-complex norm-conserving channel");
  LDFT_REQUIRE(degree == 0 || degree >= 2, "streamed CheFSI: degree must be zero (adaptive) or at least two");
  x_ = dev_.arena().alloc<c64>(i64(npw_) * nb_);
}

bool StreamedChefsi::vectors_changed() {
  std::fill(eps_.begin(), eps_.end(), 0.0);
  return true;  // solve always reorthogonalises and projects the new X from scratch
}

void StreamedChefsi::randomize(unsigned seed) {
  // Separate, fixed-width RNG streams independent of the run's band tiling. This bounds both the
  // serial MT snapshot pass and any host staging in random_start, including beyond 2^31 coefficients.
  const int width = std::min(16, kPanelElements / npw_);
  for (int j = 0; j < nb_; j += width)
    random_start(dev_, ham_.basis(), 1, std::min(width, nb_ - j), seed + 0x85ebca6bu * (j / width),
                 x_ + i64(j) * npw_);
  vectors_changed();
}

void StreamedChefsi::orthonormalize(double* initial_error) {
  ScopedTimer timer(dev_, "streamed CheFSI: Cholesky QR");
  ArenaScope scope(dev_.arena());
  const int nb = nb_;
  c64* a = dev_.arena().alloc<c64>(i64(nb) * nb);
  // Same shifted rescue as subspace.cu, without a sketch FFT or an unbounded tall TRSM workspace.
  // A failed factorisation has touched only the Gram matrix. A shifted pass preconditions X; it
  // never counts towards the two unshifted passes that enforce X^H X = I.
  for (int pass = 0; pass < 2; ++pass) {
    project(dev_, nullptr, x_, npw_, nb, tile_, a);
    if (pass == 0 && initial_error) {
      ArenaScope measure(dev_.arena());
      double* worst = dev_.arena().alloc<double>(nb);
      parallel_for(dev_, nb, [=] __device__(i64 i) {
        double largest = 0.0;
        for (int j = 0; j < nb; ++j) {
          c64 z = a[i64(j) * nb + i];
          if (i == j) z.re -= 1.0;
          const double error = norm2(z);
          if (!(error >= 0.0)) {  // propagate NaN rather than silently skipping the entry in fmax
            largest = error;
            break;
          }
          largest = fmax(largest, error);
        }
        worst[i] = largest;
      });
      std::vector<double> rows(nb);
      dev_.download(rows.data(), worst, nb * sizeof(double));
      double largest = 0.0;
      for (double error : rows) {
        LDFT_REQUIRE(std::isfinite(error), "streamed CheFSI: non-finite input Gram matrix");
        largest = std::max(largest, error);
      }
      *initial_error = std::sqrt(largest);
    }
    if (potrf_batched(dev_, a, nb, 1) != 0) {
      LDFT_REQUIRE(pass == 0, "streamed CheFSI: rank loss in the second Cholesky QR pass");
      project(dev_, nullptr, x_, npw_, nb, tile_, a);
      const auto trace = reduce_sum<1>(dev_, nb, [=] __device__(i64 j, double* acc) { acc[0] += a[j * nb + j].re; });
      const double shift = 1e-10 * trace[0] / nb;
      LDFT_REQUIRE(std::isfinite(shift) && shift > 0.0, "streamed CheFSI: invalid Gram trace");
      parallel_for(dev_, nb, [=] __device__(i64 j) { a[j * nb + j].re += shift; });
      LDFT_REQUIRE(potrf_batched(dev_, a, nb, 1) == 0, "streamed CheFSI: shifted Cholesky QR failed");
      transform(dev_, x_, npw_, nb, tile_, a, true);
      project(dev_, nullptr, x_, npw_, nb, tile_, a);
      LDFT_REQUIRE(potrf_batched(dev_, a, nb, 1) == 0, "streamed CheFSI: dependent vectors after shifted QR");
    }
    transform(dev_, x_, npw_, nb, tile_, a, true);
  }
}

EigenResult StreamedChefsi::solve(const EigenOptions& opt) {
  LDFT_REQUIRE(!opt.comm && !ham_.band_split() && !dev_.row_split(), "streamed CheFSI solves each channel independently");
  LDFT_REQUIRE(nb_ <= ham_.basis().ndim(0), "streamed CheFSI: more bands than plane waves in the active channel");
  LDFT_REQUIRE(!opt.weights || opt.weights->size() == eps_.size(), "streamed CheFSI: expected one channel of weights");
  LDFT_REQUIRE(std::isfinite(opt.tol) && opt.tol >= 0.0, "streamed CheFSI: invalid residual tolerance");
  Arena& ar = dev_.arena();
  ArenaScope scope(ar);
  const int nb = nb_, npw = npw_, nconv = opt.nconv > 0 ? std::min(opt.nconv, nb) : nb;
  double* eps = ar.alloc<double>(nb);
  double* norms = ar.alloc<double>(nb);
  std::vector<double> residual(nb);
  EigenResult result;
  ChefsiSpectrum spectrum{};
  for (;;) {
    orthonormalize();
    {
      ArenaScope ritz(ar);
      c64* a = ar.alloc<c64>(i64(nb) * nb);
      project(dev_, &ham_, x_, npw, nb, tile_, a);
      heev_batched(dev_, a, nb, eps, 1);
      dev_.download(eps_.data(), eps, sizeof(double) * nb);
      for (double value : eps_) LDFT_REQUIRE(std::isfinite(value), "streamed CheFSI: non-finite Ritz value");
      transform(dev_, x_, npw, nb, tile_, a, false);
    }
    // Reapply H to the rotated orbitals. This is the actual per-band residual, not an estimate from
    // the projected matrix (which would miss the component perpendicular to the entire subspace).
    {
      ArenaScope check(ar);
      c64* hx = ar.alloc<c64>(i64(tile_) * npw);
      for (int j = 0; j < nb; j += tile_) {
        const int nj = std::min(tile_, nb - j);
        const c64* x = x_ + i64(j) * npw;
        ham_.apply(x, hx, nj);
        reduce_rows_tiled_k<1>(dev_, nj, npw, [=] __device__(i64 b, i64 g, double* acc) {
          const i64 p = b * npw + g;
          acc[0] += norm2(hx[p] - x[p] * eps[j + b]);
        }, norms + j);
      }
      dev_.download(residual.data(), norms, sizeof(double) * nb);
    }
    result.max_residual = 0.0;
    for (int j = 0; j < nb; ++j) {
      const double weight = opt.weights ? (*opt.weights)[j] : (j < nconv ? 1.0 : 0.0);
      LDFT_REQUIRE(std::isfinite(residual[j]) && residual[j] >= 0.0 && weight >= 0.0 && weight <= 1.0,
                   "streamed CheFSI: invalid residual or weight for band " << j);
      residual[j] = weight * std::sqrt(residual[j]);
      result.max_residual = std::max(result.max_residual, residual[j]);
    }
    result.converged = result.max_residual <= opt.tol;
    if (result.converged || result.iterations >= opt.max_iter) return result;
    if (!result.iterations) {
      spectrum = chefsi_spectrum(dev_, ham_, nullptr, 10, 12345u).front();
      LDFT_REQUIRE(std::isfinite(spectrum.low) && std::isfinite(spectrum.high) && spectrum.low <= spectrum.high,
                   "streamed CheFSI: invalid Lanczos spectrum");
    }
    const double low = std::min(spectrum.low, eps_.front());
    const double top = std::max(spectrum.high, eps_.back());
    const double high = top + std::max(1e-3, 0.03 * (top - low));
    const double edge = std::max(eps_.back(), eps_.front() + 1e-3 * (high - eps_.front()));
    const int degree = filter_degree(degree_, eps_, residual, opt.tol, low, edge, high);
    filter(dev_, ham_, x_, npw, nb, tile_, degree, low, edge, high);
    ++result.iterations;
  }
}

}  // namespace ldft
