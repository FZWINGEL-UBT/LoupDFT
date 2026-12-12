#include "operators/periodic_exchange.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "core/constants.hpp"
#include "core/parallel_for.cuh"
#include "operators/ewald.hpp"

namespace ldft {
namespace {

// Broqvist, Alkauskas & Pasquarello, PRB 80, 085114 (2009), Eqs. 11-25,
// https://arxiv.org/abs/0909.1648. Differences of points on one shifted mesh
// sample the reciprocal lattice of the unshifted Born-von Karman supercell.
// chi(0) = -2 times the energy of one charge with compensating background.
// Sum the shorter series, independently of any orbital cutoff. At large omega
// Poisson summation gives the complementary SR expression, avoiding subtraction
// of two terms of order omega to recover a term of order 1/omega^2.
void zero_modes(const Lattice& cell, const std::array<int, 3>& mesh, double omega, ExxResult& result) {
  Mat3 a = cell.a();
  for (int i = 0; i < 3; ++i)
    for (double& x : a.m[i]) x *= mesh[i];
  const Lattice super(a);
  const double v = super.volume();
  result.chi = -2. * Ewald::compute(super, {{{0., 0., 0.}}}, {1.}).energy;
  if (omega == 0.) {
    result.chi_lr = 0.;
    result.chi_sr = result.chi;
    return;
  }
  const bool reciprocal = omega <= std::sqrt(kPi) / std::cbrt(v);
  const double cutoff = reciprocal ? 14. * omega : 7. / omega;
  const Mat3& vectors = reciprocal ? super.b() : super.a();
  const Mat3& dual = reciprocal ? super.a() : super.b();
  int limit[3];
  for (int i = 0; i < 3; ++i) {
    const Vec3 row{{dual.m[i][0], dual.m[i][1], dual.m[i][2]}};
    limit[i] = static_cast<int>(std::ceil(norm(row) * cutoff / kTwoPi));
  }
  double sum = 0.;
  for (int i = -limit[0]; i <= limit[0]; ++i)
    for (int j = -limit[1]; j <= limit[1]; ++j)
      for (int k = -limit[2]; k <= limit[2]; ++k) {
        if (i == 0 && j == 0 && k == 0) continue;
        const Vec3 r = vecmat({{double(i), double(j), double(k)}}, vectors);
        const double r2 = dot(r, r);
        if (r2 > cutoff * cutoff) continue;
        if (reciprocal) sum += std::exp(-.25 * r2 / omega / omega) / r2;
        else sum += std::erfc(omega * std::sqrt(r2)) / std::sqrt(r2);
      }
  if (reciprocal) {
    result.chi_lr = 2. * omega / std::sqrt(kPi) - kFourPi / v * sum;
    result.chi_sr = result.chi - result.chi_lr;
  } else {
    result.chi_sr = kPi / v / omega / omega - sum;
    result.chi_lr = result.chi - result.chi_sr;
  }
}

}  // namespace

ExchangeBounds exchange_support(const GSphere& sphere) {
  ExchangeBounds b;
  for (int a = 0; a < 3; ++a) {
    b.lo[a] = b.hi[a] = sphere.miller[a];
    for (int g = 1; g < sphere.n(); ++g) {
      b.lo[a] = std::min(b.lo[a], sphere.miller[3 * g + a]);
      b.hi[a] = std::max(b.hi[a], sphere.miller[3 * g + a]);
    }
  }
  return b;
}

namespace {

// The product u_i* u_j has Miller support [min_j-max_i, max_j-min_i].
// Its span on each axis is the sum of two intra-k spans, hence fits the
// density grid. But it need not be centred at zero: even the sign of a
// Nyquist coefficient matters for G+q. Do not mask by the G-only rho sphere.
void make_kernel(Device& dev, const PwBasis& basis, const ExchangeBounds& left, const ExchangeBounds& right,
                 int i, int j, double omega, bool half, c64* kernel) {
  const auto& dims = basis.fft_dims();
  const int nx = dims[0], ny = dims[1], nz = dims[2];
  const Mat3 b = basis.lattice().b();
  Vec3 q;
  ExchangeBounds bounds;
  for (int a = 0; a < 3; ++a) {
    q[a] = basis.kfrac()[j][a] - basis.kfrac()[i][a];
    bounds.lo[a] = right.lo[a] - left.hi[a];
    bounds.hi[a] = right.hi[a] - left.lo[a];
    LDFT_REQUIRE(bounds.hi[a] - bounds.lo[a] < dims[a], "EXX: FFT grid aliases orbital differences");
  }
  const int width = half ? nz / 2 + 1 : nz;
  parallel_for(dev, static_cast<i64>(nx) * ny * width, [=] __device__(i64 r) {
    const int d[3] = {nx, ny, nz};
    const int z = r % width;
    i64 idx = half ? r / width * nz + z : r;
    Vec3 gq;
    kernel[r] = {0., 0.};  // zero mode is handled analytically from orthonormality
    if (i == j && !r) return;
    for (int a = 2; a >= 0; --a) {
      const int m = bounds.lo[a] + (static_cast<int>(idx % d[a]) - bounds.lo[a] + d[a]) % d[a];
      if (m > bounds.hi[a]) return;
      gq[a] = double(m) + q[a];
      idx /= d[a];
    }
    const Vec3 p = vecmat(gq, b);
    const double p2 = dot(p, p);
    const double bare = kFourPi / p2;
    if (omega == 0.) {
      kernel[r] = {0., bare};
    } else {
      const double arg = -.25 * p2 / omega / omega;
      kernel[r] = {bare * exp(arg), -bare * expm1(arg)};
    }
  });
}

}  // namespace

// WaveFft's shared buffer is reused for every pair FFT. Save only two tiles
// of periodic orbitals, taking the packed/pruned Gamma layout into account.
template <class T>
void exchange_orbitals(Device& dev, WaveFft& wf, const c64* psi, int nbands, int k, int start, int count, T* out) {
  const i64 first = static_cast<i64>(k) * nbands + start;
  const i64 n = wf.nfft();
  const c64* box = wf.buffer();
  if constexpr (std::is_same_v<T, double>) {
    // Cache size is independent of the FFT batch limit. Transform two real
    // orbitals per box, including when a large density grid sets batch=1.
    for (int j = 0; j < count;) {
      const int chunk = std::min(count - j, 2 * wf.batch());
      wf.to_real_gamma<double>(psi, first + j, chunk, nbands, false);
      const BoxLayout layout = wf.layout((chunk + 1) / 2);
      parallel_for(dev, chunk * n, [=] __device__(i64 i) {
        const i64 band = i / n;
        const c64 p = box[layout.at(band / 2, i % n)];
        out[j * n + i] = band % 2 ? p.im : p.re;
      });
      j += chunk;
    }
  } else {
    for (int j = 0; j < count; j += wf.batch()) {
      const int chunk = std::min(count - j, wf.batch());
      wf.to_real<double>(psi, first + j, chunk, nbands);
      dev.copy(out + j * n, box, chunk * n * sizeof(c64));
    }
  }
}

template void exchange_orbitals<double>(Device&, WaveFft&, const c64*, int, int, int, int, double*);
template void exchange_orbitals<c64>(Device&, WaveFft&, const c64*, int, int, int, int, c64*);

namespace {

template <class T>
int pair_boxes(int count) {
  return std::is_same_v<T, double> ? (count + 1) / 2 : count;
}

}  // namespace

// At real Gamma the kernel is real and even. One complex convolution
// therefore carries two independent real products in its real and imaginary
// parts. The single-pair R2C path still uses the second box as real scratch.
template <class T>
void exchange_products(Device& dev, WaveFft& wf, const T* u, const T* v, int pairs, bool half) {
  if constexpr (std::is_same_v<T, double>) {
    if (half) {
      double* input = reinterpret_cast<double*>(wf.buffer() + wf.nfft());
      parallel_for(dev, wf.nfft(), [=] __device__(i64 t) { input[t] = u[t] * v[t]; });
      wf.fft().forward_real(input, wf.buffer(), 1);
      return;
    }
    const i64 n = wf.nfft();
    const int boxes = pair_boxes<T>(pairs);
    c64* box = wf.buffer();
    parallel_for(dev, boxes * n, [=] __device__(i64 t) {
      const i64 j = t / n, i = t + j * n;
      const double x = u[t - j * n];
      box[t] = {x * v[i], 2 * j + 1 < pairs ? x * v[i + n] : 0.};
    });
    wf.fft().forward(box, boxes);
  } else {
    const i64 n = wf.nfft();
    c64* box = wf.buffer();
    parallel_for(dev, pairs * n, [=] __device__(i64 t) { box[t] = conj_mul(u[t % n], v[t]); });
    wf.fft().forward(box, pairs);
  }
}

template void exchange_products<double>(Device&, WaveFft&, const double*, const double*, int, bool);
template void exchange_products<c64>(Device&, WaveFft&, const c64*, const c64*, int, bool);

namespace {

template <class T>
__device__ inline T pair_potential(const c64* box, const double* real, bool half, int j, i64 n, i64 r) {
  if constexpr (std::is_same_v<T, double>) {
    if (half) return real[r];
    const c64 w = box[(j / 2) * n + r];
    return (j & 1) ? w.im : w.re;
  } else {
    return box[j * n + r];
  }
}

// For C=A+iB the cross term in |C|² cancels between G and -G in
// the kernel-weighted sum. Unpack only when A and B have unequal weights:
// the self term counts once instead of twice, and virtuals count zero.
// The caller applies the multiplicity of the first lane after reduction.
__device__ inline double packed_power(const c64* box, i64 g, i64 n, int ny, int nz, int first,
                                      int occupied, int pairs, bool self) {
  const c64 c = box[g];
  const bool diagonal = self && first == 0;
  const bool second = first + 1 < occupied;
  if (first + 1 >= pairs || (!diagonal && second)) return norm2(c);
  const i64 plane = static_cast<i64>(ny) * nz;
  const i64 x = g / plane, y = (g / nz) % ny, z = g % nz;
  const i64 neg = (x ? n - x * plane : 0) + (y ? (ny - y) * nz : 0) + (z ? nz - z : 0);
  const c64 mirror = conj(box[neg]);
  const double a = .25 * norm2(c + mirror);
  return second ? a + .5 * norm2(c - mirror) : a;
}

// One pair potential updates both orbital columns. For d=conj(u)v and
// W=IFFT[v(G+q) FFT(d)], the reversed pair has potential conj(W), even
// when q is shifted and there is no time-reversal partner on the mesh.
// One thread owns a grid point and sums into u in a fixed order (including
// the diagonal only once). For real FFTs the inverse reconstructs both signs.
template <class T>
void pair_action(Device& dev, WaveFft& wf, const T* u, const T* v, T* ku, T* kv,
                 int pairs, int occupied, bool self, bool half, double wu, double wv,
                 const c64* kernel, double sr_fraction) {
  const i64 n = wf.nfft();
  const i64 spectrum = half ? wf.fft().half_size() : n;
  c64* box = wf.buffer();
  const int boxes = pair_boxes<T>(pairs);
  parallel_for(dev, boxes * spectrum, [=] __device__(i64 t) {
    const c64 w = kernel[t % spectrum];
    box[t] = box[t] * (w.re + sr_fraction * w.im);
  });
  double* real = reinterpret_cast<double*>(box + n);
  if (half) wf.fft().inverse_real(box, real, 1);
  else wf.fft().inverse(box, boxes);
  parallel_for(dev, n, [=] __device__(i64 r) {
    T sum{};
    for (int j = 0; j < pairs; ++j) {
      const i64 t = j * n + r;
      const bool reverse = j < occupied && !(self && j == 0);
      const T w = pair_potential<T>(box, real, half, j, n, r);
      if (wu != 0.) kv[t] += (wu * u[r]) * w;
      if (reverse) {
        const T x = v[t];
        if constexpr (std::is_same_v<T, double>) sum += x * w;
        else sum += conj_mul(w, x);
      }
    }
    if (occupied > int(self)) ku[r] += wv * sum;
  });
}

// Project the accumulated action once per output tile, not once per pair.
// FFTs in both directions are unnormalised. The pair FFT and this projection
// each contribute 1/N. Packed Gamma coefficients store sqrt(2) times the
// positive half-sphere, except the purely real constant coefficient.
template <class T>
void project_action(Device& dev, WaveFft& wf, int k, int first, int count, int nbands,
                    const T* field, double scale, c64* hpsi) {
  const i64 n = wf.nfft(), npw = wf.basis().npw_pad();
  const i32* index = wf.basis().d_fft_index() + k * npw;
  c64* box = wf.buffer();
  for (int j = 0; j < count; j += wf.batch()) {
    const int chunk = std::min(count - j, wf.batch());
    const T* src = field + j * n;
    if constexpr (std::is_same_v<T, double>) {
      parallel_for(dev, chunk * n, [=] __device__(i64 t) { box[t] = {src[t], 0.}; });
    } else {
      dev.copy(box, src, chunk * n * sizeof(c64));
    }
    wf.fft().forward(box, chunk);
    c64* dst = hpsi + (static_cast<i64>(k) * nbands + first + j) * npw;
    parallel_for(dev, chunk * npw, [=] __device__(i64 t) {
      const int g = index[t % npw];
      if (g < 0) return;
      c64 val = box[(t / npw) * n + g];
      if constexpr (std::is_same_v<T, double>) {
        if (g == 0) val.im = 0.;
        else val = val * 1.4142135623730950488;
      }
      dst[t] -= scale * val;
    });
  }
}

// Trial and occupied sets are distinct: all ordered k pairs, but never an
// occupied-occupied pair. With u=trial and v=occupied, only the reverse
// update of pair_action is needed. This batches over the many occupied
// sources even when the eigensolver requests only one search direction.
template <class T>
void trial_action(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                  int nocc, const c64* v, int width, double omega, bool real_fft, c64* hv) {
  ArenaScope scope(dev.arena());
  const i64 n = wf.nfft();
  const double scale = 1. / full.lattice().volume() / n / n;
  const int batch = std::min(nocc, wf.batch());
  const bool half = std::is_same_v<T, double> && real_fft && batch == 1;
  c64* kernel = dev.arena().alloc<c64>(half ? wf.fft().half_size() : n);

  // One trial, one accumulator and one source suffice. Keep at most one
  // inverse-transform batch of sources, packing two real orbitals per box.
  const i64 available = dev.arena().capacity() - dev.arena().used();
  const i64 slots = (available - 3 * 256) / static_cast<i64>(n * sizeof(T));
  LDFT_REQUIRE(slots >= 3, "EXX trials: insufficient scratch for one pair; increase arena_mb");
  const int packed = std::is_same_v<T, double> ? 2 : 1;
  const int ns = static_cast<int>(std::min<i64>(std::min(nocc, packed * batch), slots - 2));
  const int nt = static_cast<int>(std::min<i64>(width, (slots - ns) / 2));
  T* sources = dev.arena().alloc<T>(ns * n);
  T* trials = dev.arena().alloc<T>(nt * n);
  T* action = dev.arena().alloc<T>(nt * n);
  std::vector<ExchangeBounds> bounds;
  for (int k = 0; k < full.nk(); ++k) bounds.push_back(exchange_support(full.sphere(k)));

  for (int k = 0; k < full.nk(); ++k) {
    for (int a = 0; a < width; a += nt) {
      const int count = std::min(nt, width - a);
      exchange_orbitals(dev, wf, v, width, k, a, count, trials);
      dev.zero(action, count * n * sizeof(T));
      for (int q = 0; q < full.nk(); ++q) {
        make_kernel(dev, wf.basis(), bounds[k], bounds[q], k, q, omega, half, kernel);
        for (int b = 0; b < nocc; b += ns) {
          const int occupied = std::min(ns, nocc - b);
          exchange_orbitals(dev, wf, psi, nbands, q, b, occupied, sources);
          for (int i = 0; i < count; ++i) {
            const T* u = trials + i * n;
            for (int j = 0; j < occupied; j += batch) {
              const int pairs = std::min(batch, occupied - j);
              const T* src = sources + j * n;
              exchange_products(dev, wf, u, src, pairs, half);
              pair_action<T>(dev, wf, u, src, action + i * n, nullptr, pairs, pairs, false,
                             half, 0., full.kweight()[q], kernel, 0.);
            }
          }
        }
      }
      project_action(dev, wf, k, a, count, width, action, scale, hv);
    }
  }
}

template <class T>
void accumulate(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                double omega, bool real_fft, ExxResult& result, double sr_fraction, c64* hpsi) {
  ArenaScope scope(dev.arena());
  const i64 n = wf.nfft();
  const int nocc = result.nocc, nact = hpsi ? nbands : nocc;
  const double scale = 1. / full.lattice().volume() / n / n;
  // One kernel grid, two orbital tiles (+ action tiles for Fock), two
  // reduction buffers and at most 64 pieces per pair; 256 B alignment.
  const i64 available = dev.arena().capacity() - dev.arena().used();
  const i64 fixed = n * sizeof(c64) + (hpsi ? 8 : 6) * 256;
  const i64 slot = n * sizeof(T) * (hpsi ? 2 : 1);
  constexpr i64 reduction = 66 * 2 * sizeof(double);
  const i64 per = 2 * slot + reduction;
  LDFT_REQUIRE(available >= fixed + per, "EXX: insufficient scratch for one pair; increase arena_mb");
  const int batch = static_cast<int>(std::min<i64>(std::min(nocc, wf.batch()), (available - fixed) / per));
  result.fft_batch = batch;
  // For a single pair use the SCF grid's existing real forward plan. WaveFft
  // always has at least two boxes; the second holds the aligned real input.
  // Larger batches keep their planned complex transforms (no new workspace).
  const bool half = std::is_same_v<T, double> && real_fft && batch == 1;
  const i64 spectrum = half ? wf.fft().half_size() : n;
  const i64 slots = (available - fixed - batch * reduction) / slot;
  const bool single = result.nk == 1 && slots >= nact;
  const int tile_size = single ? nact : static_cast<int>(std::min<i64>(nact, slots / 2));
  c64* kernel = dev.arena().alloc<c64>(spectrum);
  T* left = dev.arena().alloc<T>(tile_size * n);
  T* right = single ? nullptr : dev.arena().alloc<T>(tile_size * n);
  T* kl = hpsi ? dev.arena().alloc<T>(tile_size * n) : nullptr;
  T* kr = hpsi && !single ? dev.arena().alloc<T>(tile_size * n) : nullptr;
  double* partial = dev.arena().alloc<double>(2 * batch);
  double* sum = dev.arena().alloc_zero<double>(2 * batch);
  c64* box = wf.buffer();
  std::vector<ExchangeBounds> bounds;
  for (int k = 0; k < result.nk; ++k) bounds.push_back(exchange_support(full.sphere(k)));
  for (int ka = 0; ka < result.nk; ++ka) {
    for (int kb = ka; kb < result.nk; ++kb) {
      make_kernel(dev, wf.basis(), bounds[ka], bounds[kb], ka, kb, omega, half, kernel);
      const double wa = full.kweight()[ka], wb = full.kweight()[kb];
      for (int a = 0; a < nact; a += tile_size) {
        if (ka == kb && a >= nocc) break;  // already handled as right-hand columns
        const int na = std::min(tile_size, nact - a);
        exchange_orbitals(dev, wf, psi, nbands, ka, a, na, left);
        if (hpsi) dev.zero(kl, na * n * sizeof(T));
        for (int b = ka == kb ? a : 0; b < nact; b += tile_size) {
          if (a >= nocc && b >= nocc) break;
          const int nb = std::min(tile_size, nact - b);
          const bool diagonal = ka == kb && a == b;
          if (!diagonal) {
            exchange_orbitals(dev, wf, psi, nbands, kb, b, nb, right);
            if (hpsi && a < nocc) dev.zero(kr, nb * n * sizeof(T));
          }
          const T* tile = diagonal ? left : right;
          for (int i = 0; i < na; ++i) {
            const T* u = left + i * n;
            const bool occ = a + i < nocc;
            const int end = occ ? nb : std::min(nb, nocc - b);
            for (int first = diagonal ? i : 0; first < end; first += batch) {
              const int pairs = std::min(batch, end - first);
              const int occupied = std::min(pairs, std::max(0, nocc - b - first));
              const bool self = diagonal && first == i;
              const T* v = tile + first * n;
              exchange_products(dev, wf, u, v, pairs, half);
              if (occ && occupied) {
                const int ny = wf.fft().n2(), nz = wf.fft().n3();
                const int rows = pair_boxes<T>(occupied);
                const bool packed = std::is_same_v<T, double> && pairs > 1;
                reduce_rows_tiled_k<2>(dev, rows, spectrum, [=] __device__(i64 pair, i64 g, double* acc) {
                  // Only the energy counts Hermitian multiplicities; z=0
                  // and the even-grid Nyquist plane already hold both signs.
                  const int z = half ? g % (nz / 2 + 1) : 0;
                  const c64* column = box + pair * spectrum;
                  const double p = packed ? packed_power(column, g, spectrum, ny, nz, 2 * pair, occupied, pairs, self)
                                          : norm2(column[g]) * (z && 2 * z != nz ? 2. : 1.);
                  acc[0] += p * kernel[g].re;
                  acc[1] += p * kernel[g].im;
                }, partial);
                parallel_for(dev, 2 * rows, [=] __device__(i64 t) {
                  const double multiplicity = self && t < 2 ? 1. : 2.;
                  sum[t] += multiplicity * (wa * wb) * partial[t];
                });
              }
              if (hpsi) {
                pair_action(dev, wf, u, v, kl + i * n, (diagonal ? kl : kr) + first * n,
                            pairs, occupied, self, half, occ ? wa : 0., wb, kernel, sr_fraction);
              }
            }
          }
          if (hpsi && !diagonal && a < nocc) project_action(dev, wf, kb, b, nb, nbands, kr, scale, hpsi);
        }
        if (hpsi) project_action(dev, wf, ka, a, na, nbands, kl, scale, hpsi);
      }
    }
  }
  const auto totals = reduce_sum<2>(dev, batch, [=] __device__(i64 i, double* acc) {
    acc[0] += sum[2 * i];
    acc[1] += sum[2 * i + 1];
  });
  // Spin degeneracy cancels the 1/2. Each forward transform is unnormalised.
  // Only equal occupied states at the same k have a nonzero Q=0 overlap.
  result.e_x_lr = -scale * totals[0] - nocc * result.chi_lr;
  result.e_x_sr = -scale * totals[1] - nocc * result.chi_sr;
  result.e_x = result.e_x_lr + result.e_x_sr;
  LDFT_REQUIRE(std::isfinite(result.e_x), "EXX: nonfinite exchange energy");
}

ExxResult evaluate(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands, int nocc,
                   const std::array<int, 3>& mesh, double omega, double sr_fraction, bool real_fft, c64* hpsi) {
  ExxResult result{};
  result.nocc = nocc;
  result.nk = full.nk();
  zero_modes(full.lattice(), mesh, omega, result);
  if (wf.basis().gamma_half()) accumulate<double>(dev, wf, full, psi, nbands, omega, real_fft, result, sr_fraction, hpsi);
  else accumulate<c64>(dev, wf, full, psi, nbands, omega, false, result, sr_fraction, hpsi);
  return result;
}

}  // namespace

void add_exchange_trials(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                         int nocc, const c64* v, int width, double omega, bool real_fft, c64* hv) {
  if (wf.basis().gamma_half()) trial_action<double>(dev, wf, full, psi, nbands, nocc, v, width, omega, real_fft, hv);
  else trial_action<c64>(dev, wf, full, psi, nbands, nocc, v, width, omega, false, hv);
}

ExxResult exchange_energy(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                          int nocc, const std::array<int, 3>& mesh, double omega, double gap, bool real_fft) {
  auto result = evaluate(dev, wf, full, psi, nbands, nocc, mesh, omega, 0., real_fft, nullptr);
  result.gap = gap;
  return result;
}

ExxResult add_exchange(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                       int nocc, const std::array<int, 3>& mesh, double omega, double sr_fraction,
                       bool real_fft, c64* hpsi) {
  auto result = evaluate(dev, wf, full, psi, nbands, nocc, mesh, omega, sr_fraction, real_fft, hpsi);
  // The G+q=0 term is -chi times the occupied projector, not a shift of
  // the whole Hamiltonian. For this orthonormal block P_occ psi = [psi_o,0].
  // The mesh quadrature weight is already included in the supercell chi.
  const i64 npw = wf.basis().npw_pad();
  const double chi = result.chi_lr + sr_fraction * result.chi_sr;
  parallel_for(dev, result.nk * nocc * npw, [=] __device__(i64 t) {
    const i64 row = t / (nocc * npw);
    const i64 j = t + row * (nbands - nocc) * npw;
    hpsi[j] -= chi * psi[j];
  });
  return result;
}

namespace {

// Generalized fractional-occupation pair action: source weights fw[j] per pair j in [0, pairs).
template <class T>
void pair_action_occ(Device& dev, WaveFft& wf, const T* u, const T* v, T* ku, T* kv,
                     int pairs, bool half, double wu, const double* d_wv,
                     const c64* kernel, double sr_fraction) {
  const i64 n = wf.nfft();
  const i64 spectrum = half ? wf.fft().half_size() : n;
  c64* box = wf.buffer();
  const int boxes = pair_boxes<T>(pairs);
  parallel_for(dev, boxes * spectrum, [=] __device__(i64 t) {
    const c64 w = kernel[t % spectrum];
    box[t] = box[t] * (w.re + sr_fraction * w.im);
  });
  double* real = reinterpret_cast<double*>(box + n);
  if (half) wf.fft().inverse_real(box, real, 1);
  else wf.fft().inverse(box, boxes);
  parallel_for(dev, n, [=] __device__(i64 r) {
    T sum{};
    for (int j = 0; j < pairs; ++j) {
      const i64 t = j * n + r;
      const T w = pair_potential<T>(box, real, half, j, n, r);
      if (wu != 0. && kv) kv[t] += (wu * u[r]) * w;
      const double wv = d_wv[j];
      if (wv != 0.) {
        const T x = v[t];
        if constexpr (std::is_same_v<T, double>) sum += wv * (x * w);
        else sum += conj_mul(w, x) * wv;
      }
    }
    if (ku) ku[r] += sum;
  });
}

template <class T>
void accumulate_occ(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                    const double* occ_k, int nocc_max, double omega, double sr_fraction,
                    double spin_weight, bool real_fft, ExxResult& result, c64* hpsi) {
  ArenaScope scope(dev.arena());
  const i64 n = wf.nfft();
  const int nk = full.nk();
  const int nact = hpsi ? nbands : nocc_max;
  const double scale = 1. / full.lattice().volume() / n / n;
  const int batch = std::min(std::max(1, nact), wf.batch());
  result.fft_batch = batch;
  const bool half = std::is_same_v<T, double> && real_fft && batch == 1;
  const i64 spectrum = half ? wf.fft().half_size() : n;

  c64* kernel = dev.arena().alloc<c64>(spectrum);
  T* left = dev.arena().alloc<T>(static_cast<i64>(nact) * n);
  T* right = nk > 1 ? dev.arena().alloc<T>(static_cast<i64>(nact) * n) : nullptr;
  T* kl = hpsi ? dev.arena().alloc<T>(static_cast<i64>(nact) * n) : nullptr;
  T* kr = (hpsi && nk > 1) ? dev.arena().alloc<T>(static_cast<i64>(nact) * n) : nullptr;
  double* partial = dev.arena().alloc<double>(2 * batch);
  double* d_wv = dev.arena().alloc<double>(batch);
  std::vector<double> h_wv(batch);
  std::vector<double> h_partial(2 * batch);

  std::vector<ExchangeBounds> bounds;
  for (int k = 0; k < nk; ++k) bounds.push_back(exchange_support(full.sphere(k)));

  double e_lr_sum = 0.0, e_sr_sum = 0.0;
  c64* box = wf.buffer();
  const int ny = wf.fft().n2(), nz = wf.fft().n3();

  for (int ka = 0; ka < nk; ++ka) {
    exchange_orbitals<T>(dev, wf, psi, nbands, ka, 0, nact, left);
    if (hpsi) dev.zero(kl, static_cast<i64>(nact) * n * sizeof(T));
    for (int kb = ka; kb < nk; ++kb) {
      const bool diag_k = (ka == kb);
      make_kernel(dev, wf.basis(), bounds[ka], bounds[kb], ka, kb, omega, half, kernel);
      const double wa = full.kweight()[ka], wb = full.kweight()[kb];
      if (!diag_k) {
        exchange_orbitals<T>(dev, wf, psi, nbands, kb, 0, nact, right);
        if (hpsi) dev.zero(kr, static_cast<i64>(nact) * n * sizeof(T));
      }
      const T* tile = diag_k ? left : right;
      for (int i = 0; i < nact; ++i) {
        const double fi = occ_k[ka * nbands + i];
        if (diag_k && i >= nocc_max) break;
        const T* u = left + static_cast<i64>(i) * n;
        const int j_start = diag_k ? i : 0;
        const int j_end = (fi > 1.0e-12) ? nact : nocc_max;
        for (int first = j_start; first < j_end; first += batch) {
          const int pairs = std::min(batch, j_end - first);
          bool any_act = (fi > 1.0e-12);
          for (int p = 0; p < pairs; ++p) {
            const int jb = first + p;
            const double fj = occ_k[kb * nbands + jb];
            const bool rev = !(diag_k && jb == i);
            h_wv[p] = rev ? (wb * fj) : 0.0;
            if (fj > 1.0e-12) any_act = true;
          }
          if (!any_act) continue;
          const T* v = tile + static_cast<i64>(first) * n;
          exchange_products<T>(dev, wf, u, v, pairs, half);

          if (fi > 1.0e-12) {
            // Unpack per-pair power cleanly (exact even for arbitrary fractional fj!)
            const bool packed = std::is_same_v<T, double> && pairs > 1;
            const i64 plane = static_cast<i64>(ny) * nz;
            reduce_rows_tiled_k<2>(dev, pairs, spectrum, [=] __device__(i64 p_idx, i64 g, double* acc) {
              double pw = 0.0;
              if (packed) {
                const c64* col = box + (p_idx / 2) * spectrum;
                const i64 x = g / plane, y = (g / nz) % ny, z = g % nz;
                const i64 neg = (x ? spectrum - x * plane : 0) + (y ? (ny - y) * nz : 0) + (z ? nz - z : 0);
                const c64 c = col[g], m = col[neg];
                const c64 val = (p_idx & 1) ? c64{(c.im + m.im) * 0.5, (m.re - c.re) * 0.5}
                                            : c64{(c.re + m.re) * 0.5, (c.im - m.im) * 0.5};
                pw = norm2(val);
              } else {
                const int z = half ? static_cast<int>(g % (nz / 2 + 1)) : 0;
                pw = norm2(box[p_idx * spectrum + g]) * (half && z && 2 * z != nz ? 2.0 : 1.0);
              }
              acc[0] += pw * kernel[g].re;
              acc[1] += pw * kernel[g].im;
            }, partial);
            dev.download(h_partial.data(), partial, 2 * pairs * sizeof(double));
            for (int p = 0; p < pairs; ++p) {
              const int jb = first + p;
              const double fj = occ_k[kb * nbands + jb];
              if (fj <= 1.0e-12) continue;
              const double mult = (diag_k && jb == i) ? 1.0 : 2.0;
              const double w = mult * (wa * wb) * (fi * fj);
              e_lr_sum += w * h_partial[2 * p];
              e_sr_sum += w * h_partial[2 * p + 1];
            }
          }
          if (hpsi) {
            dev.upload(d_wv, h_wv.data(), pairs * sizeof(double));
            pair_action_occ<T>(dev, wf, u, v, kl + static_cast<i64>(i) * n,
                               (diag_k ? kl : kr) + static_cast<i64>(first) * n,
                               pairs, half, wa * fi, d_wv, kernel, sr_fraction);
          }
        }
      }
      if (hpsi && !diag_k) project_action(dev, wf, kb, 0, nact, nbands, kr, scale, hpsi);
    }
    if (hpsi) project_action(dev, wf, ka, 0, nact, nbands, kl, scale, hpsi);
  }

  double zero_sum = 0.0;
  for (int k = 0; k < nk; ++k) {
    const double wk = full.kweight()[k];
    for (int i = 0; i < nbands; ++i) {
      const double f = occ_k[k * nbands + i];
      zero_sum += wk * f * f;
    }
  }
  const double half_gs = 0.5 * spin_weight;
  result.e_x_lr = -half_gs * (scale * e_lr_sum + zero_sum * result.chi_lr);
  result.e_x_sr = -half_gs * (scale * e_sr_sum + zero_sum * result.chi_sr);
  result.e_x = result.e_x_lr + result.e_x_sr;
  LDFT_REQUIRE(std::isfinite(result.e_x), "EXX (occ): nonfinite exchange energy");
}

template <class T>
void trial_action_occ(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                      const double* occ_k, int nocc_max, const c64* v, int width, double omega,
                      bool real_fft, c64* hv) {
  ArenaScope scope(dev.arena());
  const i64 n = wf.nfft();
  const double scale = 1. / full.lattice().volume() / n / n;
  const int batch = std::min(std::max(1, nocc_max), wf.batch());
  const bool half = std::is_same_v<T, double> && real_fft && batch == 1;
  c64* kernel = dev.arena().alloc<c64>(half ? wf.fft().half_size() : n);
  double* d_wv = dev.arena().alloc<double>(batch);
  std::vector<double> h_wv(batch);

  T* sources = dev.arena().alloc<T>(static_cast<i64>(nocc_max) * n);
  T* trials = dev.arena().alloc<T>(static_cast<i64>(width) * n);
  T* action = dev.arena().alloc<T>(static_cast<i64>(width) * n);
  std::vector<ExchangeBounds> bounds;
  for (int k = 0; k < full.nk(); ++k) bounds.push_back(exchange_support(full.sphere(k)));

  for (int k = 0; k < full.nk(); ++k) {
    exchange_orbitals<T>(dev, wf, v, width, k, 0, width, trials);
    dev.zero(action, static_cast<i64>(width) * n * sizeof(T));
    for (int q = 0; q < full.nk(); ++q) {
      make_kernel(dev, wf.basis(), bounds[k], bounds[q], k, q, omega, half, kernel);
      exchange_orbitals<T>(dev, wf, psi, nbands, q, 0, nocc_max, sources);
      for (int i = 0; i < width; ++i) {
        const T* u = trials + static_cast<i64>(i) * n;
        for (int j = 0; j < nocc_max; j += batch) {
          const int pairs = std::min(batch, nocc_max - j);
          bool any = false;
          for (int p = 0; p < pairs; ++p) {
            const double f = occ_k[q * nbands + j + p];
            h_wv[p] = full.kweight()[q] * f;
            if (f > 1.0e-12) any = true;
          }
          if (!any) continue;
          dev.upload(d_wv, h_wv.data(), pairs * sizeof(double));
          const T* src = sources + static_cast<i64>(j) * n;
          exchange_products<T>(dev, wf, u, src, pairs, half);
          pair_action_occ<T>(dev, wf, u, src, action + static_cast<i64>(i) * n, nullptr,
                             pairs, half, 0.0, d_wv, kernel, 0.0);
        }
      }
    }
    project_action(dev, wf, k, 0, width, width, action, scale, hv);
  }
}

}  // namespace

ExxResult add_exchange_occ(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                           const double* occ_k, const std::array<int, 3>& mesh, double omega,
                           double sr_fraction, double spin_weight, bool real_fft, c64* hpsi) {
  const int nk = full.nk();
  int nocc_max = 0;
  int fixed_nocc = -1;
  bool is_fixed_int = true;
  for (int k = 0; k < nk; ++k) {
    int cnt = 0;
    for (int b = 0; b < nbands; ++b) {
      const double f = occ_k[k * nbands + b];
      if (f > 1.0e-12) nocc_max = std::max(nocc_max, b + 1);
      if (std::abs(f - 1.0) <= 1.0e-12 && b == cnt) {
        ++cnt;
      } else if (std::abs(f) > 1.0e-12) {
        is_fixed_int = false;
      }
    }
    if (fixed_nocc < 0) fixed_nocc = cnt;
    else if (cnt != fixed_nocc) is_fixed_int = false;
  }

  if (nocc_max == 0) {
    ExxResult zero{};
    zero.nk = nk;
    zero_modes(full.lattice(), mesh, omega, zero);
    return zero;
  }

  // Fast path: uniform integer insulating occupations (including nspin=2 magnetic insulators!).
  if (is_fixed_int && fixed_nocc > 0) {
    ExxResult r = hpsi ? add_exchange(dev, wf, full, psi, nbands, fixed_nocc, mesh, omega, sr_fraction, real_fft, hpsi)
                       : evaluate(dev, wf, full, psi, nbands, fixed_nocc, mesh, omega, sr_fraction, real_fft, nullptr);
    const double half_gs = 0.5 * spin_weight;
    r.e_x_lr *= half_gs;
    r.e_x_sr *= half_gs;
    r.e_x *= half_gs;
    return r;
  }

  ExxResult result{};
  result.nocc = nocc_max;
  result.nk = nk;
  zero_modes(full.lattice(), mesh, omega, result);
  if (wf.basis().gamma_half())
    accumulate_occ<double>(dev, wf, full, psi, nbands, occ_k, nocc_max, omega, sr_fraction, spin_weight, real_fft, result, hpsi);
  else
    accumulate_occ<c64>(dev, wf, full, psi, nbands, occ_k, nocc_max, omega, sr_fraction, spin_weight, false, result, hpsi);

  if (hpsi) {
    ArenaScope zscope(dev.arena());
    const i64 npw = wf.basis().npw_pad();
    const double chi = result.chi_lr + sr_fraction * result.chi_sr;
    double* d_occ = dev.arena().alloc<double>(static_cast<i64>(nk) * nbands);
    dev.upload(d_occ, occ_k, static_cast<std::size_t>(nk) * nbands * sizeof(double));
    parallel_for(dev, static_cast<i64>(nk) * nbands * npw, [=] __device__(i64 t) {
      const i64 kb = t / npw;
      const double f = d_occ[kb];
      if (f != 0.0) hpsi[t] -= (chi * f) * psi[t];
    });
  }
  return result;
}

void add_exchange_trials_occ(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                             const double* occ_k, const c64* v, int width, double omega, bool real_fft, c64* hv) {
  const int nk = full.nk();
  int nocc_max = 0;
  int fixed_nocc = -1;
  bool is_fixed_int = true;
  for (int k = 0; k < nk; ++k) {
    int cnt = 0;
    for (int b = 0; b < nbands; ++b) {
      const double f = occ_k[k * nbands + b];
      if (f > 1.0e-12) nocc_max = std::max(nocc_max, b + 1);
      if (std::abs(f - 1.0) <= 1.0e-12 && b == cnt) ++cnt;
      else if (std::abs(f) > 1.0e-12) is_fixed_int = false;
    }
    if (fixed_nocc < 0) fixed_nocc = cnt;
    else if (cnt != fixed_nocc) is_fixed_int = false;
  }
  if (nocc_max == 0) return;
  if (is_fixed_int && fixed_nocc > 0) {
    add_exchange_trials(dev, wf, full, psi, nbands, fixed_nocc, v, width, omega, real_fft, hv);
    return;
  }
  if (wf.basis().gamma_half())
    trial_action_occ<double>(dev, wf, full, psi, nbands, occ_k, nocc_max, v, width, omega, real_fft, hv);
  else
    trial_action_occ<c64>(dev, wf, full, psi, nbands, occ_k, nocc_max, v, width, omega, false, hv);
}

}  // namespace ldft
