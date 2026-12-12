#include "derived/periodic_response.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "core/parallel_for.cuh"
#include "derived/periodic_gram.hpp"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"

namespace ldft {
namespace {

template <class T>
struct ResponseSpace {
  int nt, n;  // forward transitions, total columns (including the backward sector except at real Gamma)
  double *gap, *diagonal, *poles;
  T* matrix;  // full Coulomb Gram, then the Hermitian spectral problem
};

// The same reservation before GKS and in the actual response arena. The LR Gram dies before
// diagonalization, so its storage and the pair-FFT scratch are available to the eigensolver.
template <class T>
ResponseSpace<T> reserve_response(Device& dev, const PwBasis& basis, int nbands, int nocc, int ncore) {
  const int nk = basis.nk(), panels = std::is_same_v<T, double> ? 1 : 2;
  LDFT_REQUIRE(nk > 0 && ncore >= 0 && ncore < nocc && nocc < nbands,
               "periodic TenXC response requires 0 <= ncore < nocc < nbands");
  const i64 pairs = static_cast<i64>(nocc - ncore) * (nbands - nocc);
  LDFT_REQUIRE(pairs <= std::numeric_limits<int>::max() / panels / nk,
               "periodic TenXC response dimension exceeds the dense solver integer range");
  const int nt = static_cast<int>(pairs * nk), n = nt * panels;
  auto& ar = dev.arena();
  const std::size_t room = ar.capacity() - ar.used();
  LDFT_REQUIRE(static_cast<std::size_t>(n) <= room / (2 * sizeof(T)) / n,
               "periodic TenXC response: two " << n << " x " << n << " Grams exceed " << room
               << " available arena bytes; increase arena_mb for the requested band space");
  const std::size_t matrix = static_cast<std::size_t>(n) * n * sizeof(T);
  const std::size_t gram = 2 * matrix + 3 * n * sizeof(double) + 5 * 255 + periodic_gram_bytes(basis);
  LDFT_REQUIRE(gram <= room, "periodic TenXC response: Gram and FFT panels need " << gram << " arena bytes, "
               << room << " available; increase arena_mb for the requested band space");
  ResponseSpace<T> r{nt, n, ar.alloc<double>(n), ar.alloc<double>(n), ar.alloc<double>(n),
                     ar.alloc<T>(static_cast<i64>(n) * n)};
  const auto scratch = dense_solver::eigvals_bytes(dev, r.matrix, n, r.poles, basis.gamma_half());
  LDFT_REQUIRE(scratch <= ar.capacity() - ar.used(), "periodic TenXC response: " << n
               << " x " << n << " eigensolver needs " << scratch << " scratch bytes, "
               << ar.capacity() - ar.used() << " available; increase arena_mb for the requested band space");
  return r;
}

// At real Gamma the channels decouple. The squared positive poles are the
// eigenvalues of D^2 + 4 sqrt(D) J_lr sqrt(D). Only the upper triangle is read.
void plasmon_matrix(Device& dev, const ResponseSpace<double>& r, const double* lr) {
  const int n = r.n;
  const double* gap = r.gap;
  double *diagonal = r.diagonal, *a = r.matrix;
  parallel_for(dev, static_cast<i64>(n) * n, [=] __device__(i64 p) {
    const i64 i = p % n, j = p / n;
    if (i == j) diagonal[i] = gap[i] + 2. * lr[p];
    if (i <= j) a[p] = (i == j ? gap[i] * gap[i] : 0.) + 4. * sqrt(gap[i] * gap[j]) * lr[p];
  });
}

// Spin-adapted direct RPA plasmon trace (Furche, J. Chem. Phys. 129, 114105 (2008);
// Scuseria, Henderson & Sorensen, J. Chem. Phys. 129, 231101 (2008)). With complex Bloch
// orbitals at an arbitrary twist the two sets of poles are independent. In the common q frame
// H = D + 2 J_lr, S = diag(+I,-I). The eigenvalues of S H are those of R S R^H for H = R^H R.
// This reduces both sectors to one Hermitian problem without a time-reversal gauge or a
// closure assumption on truncated virtual bands. No exchange head belongs in J: <i|a> = 0.
void plasmon_matrix(Device& dev, const ResponseSpace<c64>& r, c64* lr) {
  const int nt = r.nt, n = r.n;
  const i64 nn = static_cast<i64>(n) * n;
  const double* gap = r.gap;
  double* diagonal = r.diagonal;
  parallel_for(dev, n, [=] __device__(i64 i) { diagonal[i] = gap[i] + 2. * lr[i * (n + 1LL)].re; });
  parallel_for(dev, nn, [=] __device__(i64 p) {
    const i64 i = p % n, j = p / n;
    if (i <= j) lr[p] = i == j ? c64{diagonal[i], 0.} : 2. * lr[p];
  });
  LDFT_REQUIRE(dense_solver::potrf_batched(dev, lr, n, 1) == 0,
               "periodic TenXC response: Cholesky failed for D + 2 J_lr");
  parallel_for(dev, nn, [=] __device__(i64 p) {
    if (p % n > p / n) lr[p] = {0., 0.};
  });
  // -R_- R_-^H, then add R_+ R_+^H only to the nonzero top left block of the latter.
  const c64* minus = lr + static_cast<i64>(nt) * n;
  gemm_batched(dev, 'N', 'C', n, n, nt, {-1., 0.}, minus, n, 0, minus, n, 0, {0., 0.}, r.matrix, n, 0, 1);
  gemm_batched(dev, 'N', 'C', nt, nt, nt, {1., 0.}, lr, n, 0, lr, n, 0, {1., 0.}, r.matrix, n, 0, 1);
}

template <class T>
double plasmon_energy(Device& dev, const ResponseSpace<T>& r) {
  constexpr bool real = std::is_same_v<T, double>;
  dense_solver::eigvals(dev, r.matrix, r.n, r.poles, real);
  const int nt = r.nt;
  const double *poles = r.poles, *diagonal = r.diagonal;
  const auto sum = reduce_sum<2>(dev, r.n, [=] __device__(i64 i, double* a) {
    const double x = poles[i];
    a[0] += (real ? sqrt(x) : fabs(x)) - diagonal[i];
    // Sylvester's law of inertia requires nt negative and nt positive poles (ascending).
    if (real || i >= nt ? !(x > 0.) : !(x < 0.)) a[1] += 1.;
  });
  LDFT_REQUIRE(sum[1] == 0. && std::isfinite(sum[0]), "periodic TenXC response: invalid plasmon spectrum");
  // 1/2 for the positive-frequency trace; 1/2 again when counting both signs.
  return (real ? .5 : .25) * sum[0];
}

__device__ inline double pair_square(double x) { return x * x; }
__device__ inline double pair_square(c64 x) { return norm2(x); }

// Canonical opposite-spin MP2 (spin decomposition: Grimme, JCP 118, 9095 (2003)). Only
// (+q,-q) matrix elements conserve momentum. Each Gram already carries 1/Nk; its modulus
// squared gives both internal k weights. OS(full)-OS(LR) retains the SR x LR cross term.
template <class T>
std::array<double, 2> opposite_spin(Device& dev, const ResponseSpace<T>& r, const T* lr) {
  const int nt = r.nt, n = r.n, offset = n - nt;
  const double* gap = r.gap;
  const T* full = r.matrix;
  return reduce_sum<2>(dev, static_cast<i64>(nt) * nt, [=] __device__(i64 p, double* a) {
    const i64 i = p % nt, j = offset + p / nt;
    // At real Γ the two sectors coincide, so sum the stored triangle twice
    // off the diagonal. Otherwise (i,j) already lies in the (+q,-q) block.
    constexpr bool real = std::is_same_v<T, double>;
    if (real && i > j) return;
    const i64 k = i + n * j;
    const double weight = (real && i != j ? 2. : 1.) / (gap[i] + gap[j]);
    a[0] -= pair_square(lr[k]) * weight;
    a[1] -= pair_square(full[k]) * weight;
  });
}

using Index = std::array<int, 3>;

// Index the validated full Cartesian mesh relative to its first point. Only differences
// are multiples of 1/mesh: the common twist need not itself be commensurate or TR invariant.
int shifted(const Index& k, const Index& q, int sign, const Index& mesh) {
  int code = 0;
  for (int a = 0; a < 3; ++a) code = code * mesh[a] + (k[a] + sign * q[a] + mesh[a]) % mesh[a];
  return code;
}

template <class T>
PeriodicResponseResult response(Device& dev, WaveFft& wave, const PwBasis& full, const c64* psi,
                                 const double* energies, int nbands, int nocc, int ncore, double omega,
                                 const Index& mesh) {
  auto& ar = dev.arena();
  ArenaScope scope(ar);
  const auto r = reserve_response<T>(dev, wave.basis(), nbands, nocc, ncore);
  const int nk = full.nk(), nv = nbands - nocc;
  constexpr bool real = std::is_same_v<T, double>;
  const auto& points = full.kfrac();
  std::vector<Index> pos(nk);
  std::vector<int> slot(nk), plus(nk), minus(nk);
  double highest = -std::numeric_limits<double>::infinity(), lowest = std::numeric_limits<double>::infinity();
  for (int k = 0; k < nk; ++k) {
    for (int a = 0; a < 3; ++a) {
      const auto step = std::llround((points[k][a] - points[0][a]) * mesh[a]);
      pos[k][a] = static_cast<int>((step % mesh[a] + mesh[a]) % mesh[a]);
    }
    slot[shifted({}, pos[k], 1, mesh)] = k;
    const double* e = energies + static_cast<i64>(k) * nbands;
    for (int i = 0; i < nbands; ++i) {
      LDFT_REQUIRE(std::isfinite(e[i]), "periodic TenXC response: nonfinite GKS energy");
      if (i < nocc) highest = std::max(highest, e[i]);
      else lowest = std::min(lowest, e[i]);
    }
  }
  LDFT_REQUIRE(lowest - highest > 1.e-14 && std::isfinite(lowest - highest),
               "periodic TenXC response requires a positive indirect GKS gap");

  PeriodicResponseResult result{0., 0., 0., r.nt, nk, 0};
  std::vector<double> gap(r.n);
  for (const auto& step : pos) {
    // q -> -q swaps the two panels and conjugates the product basis, reversing the signed
    // spectrum but not its absolute trace or the OS sum. Self-inverse boundary points count once.
    const int forward = shifted({}, step, 1, mesh), backward = shifted({}, step, -1, mesh);
    if (forward > backward) continue;
    const double weight = (forward == backward ? 1. : 2.) / nk;
    Vec3 q;
    for (int a = 0; a < 3; ++a) q[a] = static_cast<double>(step[a] > mesh[a] / 2 ? step[a] - mesh[a] : step[a]) / mesh[a];
    for (int k = 0; k < nk; ++k) {
      plus[k] = slot[shifted(pos[k], step, 1, mesh)];
      minus[k] = slot[shifted(pos[k], step, -1, mesh)];
      const double* eo = energies + static_cast<i64>(k) * nbands;
      const double* ep = energies + static_cast<i64>(plus[k]) * nbands + nocc;
      const double* em = energies + static_cast<i64>(minus[k]) * nbands + nocc;
      for (int i = ncore; i < nocc; ++i) {
        const int base = (k * (nocc - ncore) + i - ncore) * nv;
        for (int a = 0; a < nv; ++a) {
          gap[base + a] = ep[a] - eo[i];
          if (!real) gap[r.nt + base + a] = em[a] - eo[i];
        }
      }
    }
    dev.upload(r.gap, gap.data(), gap.size() * sizeof(double));
    {
      ArenaScope pair_scope(ar);
      T* lr = ar.alloc<T>(static_cast<i64>(r.n) * r.n);
      const int ng = periodic_gram(dev, wave, full, psi, nbands, nocc, ncore, q, plus, minus, omega, r.matrix, lr);
      result.ngmax = std::max(result.ngmax, ng);
      if (ng == 0) continue;
      const auto os = opposite_spin(dev, r, lr);
      LDFT_REQUIRE(std::isfinite(os[0]) && std::isfinite(os[1]), "periodic TenXC response: nonfinite OS energy");
      result.os_lr += weight * os[0];
      result.os_full += weight * os[1];
      plasmon_matrix(dev, r, lr);
    }
    result.drpa += weight * plasmon_energy(dev, r);
  }
  return result;
}

}  // namespace

void require_response_size(Device& dev, const PwBasis& basis, int nbands, int nocc, int ncore) {
  ArenaScope scope(dev.arena());
  if (basis.gamma_half()) reserve_response<double>(dev, basis, nbands, nocc, ncore);
  else reserve_response<c64>(dev, basis, nbands, nocc, ncore);
}

PeriodicResponseResult periodic_response(Device& dev, WaveFft& wave, const PwBasis& full, const c64* psi,
                                         const double* energies, int nbands, int nocc, int ncore, double omega,
                                         const Index& mesh) {
  const auto solve = wave.basis().gamma_half() ? response<double> : response<c64>;
  return solve(dev, wave, full, psi, energies, nbands, nocc, ncore, omega, mesh);
}

}  // namespace ldft
