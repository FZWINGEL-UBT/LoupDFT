// Layer 3: GIAO magnetic response (Wolinski, Hinton & Pulay, JACS 112, 8251-8260, 1990).
// Three independent preconditioned CG recurrences (Hestenes & Stiefel, J. Res. NBS 49,
// 409-436, 1952), sharing the exchange build but not the step lengths.
#include "operators/gto_cphf.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft::gto {
namespace {

__device__ inline double gap(const double* energy, int occ, int virt, i64 j) {
  return energy[occ + j % virt] - energy[j / virt];
}

// Alternate old and new dot products, each (r.r, r.z) per direction. The
// second reduction completes the step before the one scalar download per CG cycle.
struct Dots {
  double sums[2][6];
  double pap[3];
};

double worst_relative(const double* rr, const double* bb) {
  double worst = 0.0;
  for (int x = 0; x < 3; ++x) {
    if (bb[x] > 0) {
      const double rel = std::sqrt(rr[2 * x]) / std::sqrt(bb[x]);
      if (!std::isfinite(rel)) return rel;
      worst = std::max(worst, rel);
    }
  }
  return worst;
}

}  // namespace

int cphf_solve(Device& dev, int n, int occ, const double* coeff, const double* energy, const double* rhs,
               double hybrid, double tol, int max_cycle, CphfProduct predictor, CphfProduct replacement,
               const std::function<void(const double*, double*, CphfProduct)>& exchange, double* u, double* relative) {
  const int virt = n - occ;
  const i64 nn = i64(n) * n, no = i64(n) * occ, vo = i64(virt) * occ;
  *relative = 0.0;
  if (!vo) return 0;
  if (hybrid == 0.0) {
    parallel_for(dev, 3 * vo, [=] __device__(i64 i) { u[i] = rhs[i] / gap(energy, occ, virt, i % vo); });
    return 0;
  }

  Arena& arena = dev.arena();
  ArenaScope scope(arena);
  double* k = arena.alloc<double>(3 * nn);
  double* factors = arena.alloc<double>(3 * no);
  double* p = arena.alloc<double>(3 * vo);
  double* r = arena.alloc<double>(3 * vo);
  Dots* dots = arena.alloc<Dots>(1);
  const double* cv = coeff + no;
  // D1 = X Co^T - Co X^T, X = 2 Cv p. Contract K with Co first. Once K Co
  // is in factors, the projection fits at the front of K itself.
  auto project = [&](const double* v, CphfProduct precision) {
    gemm_batched(dev, 'N', 'N', n, occ, virt, 2.0, cv, n, 0, v, virt, vo, 0.0, factors, n, no, 3);
    {
      ArenaScope scratch(arena);
      exchange(factors, k, precision);
    }
    gemm_batched(dev, 'N', 'N', n, occ, n, 1.0, k, n, nn, coeff, n, 0, 0.0, factors, n, no, 3);
    gemm_batched(dev, 'T', 'N', virt, occ, n, 1.0, cv, n, 0, factors, n, no, 0.0, k, virt, vo, 3);
  };

  // A TF32 recurrence can report a tiny residual while the recomputed
  // residual is still O(1e-4). Switch to explicit replacement at that
  // scale; only the replaced residual and its corrections can satisfy tol.
  const double predictor_tol = predictor == CphfProduct::Tf32 ? 1e-4 : 1e-5;
  int iterations = 0;
  double bb[3]{};
  double* du = u;
  for (int outer = 0; outer < 6; ++outer) {
    const double inner = outer ? std::min(0.1, std::max(1e-5, 0.3 * tol / *relative)) : predictor_tol;
    // The first solve writes u directly. Accumulate subsequent corrections
    // separately so their small steps are not rounded against the full solution.
    if (outer == 1) du = arena.alloc<double>(3 * vo);
    reduce_rows_tiled_k<2>(dev, 3, vo, [=] __device__(i64 x, i64 j, double* a) {
      const i64 i = x * vo + j;
      const double b = outer ? r[i] : rhs[i];
      if (!outer) r[i] = b;
      du[i] = 0.0;
      const double z = b / gap(energy, occ, virt, j);
      p[i] = z;
      a[0] += b * b;
      a[1] += b * z;
    }, dots->sums[0]);

    double inner_bb[3]{};
    CphfProduct product = outer ? CphfProduct::Single : predictor;
    for (int cycle = 0; cycle < max_cycle; ++cycle) {
      ++iterations;
      project(p, product);
      const int prev = cycle & 1, next = 1 - prev;
      // A p = (ev - eo) p - ax/2 Cv^T K[D1] Co. Reuse K for Ap and
      // factors for the preconditioned residual until the next projection.
      reduce_rows_tiled_k<1>(dev, 3, vo, [=] __device__(i64 x, i64 j, double* a) {
        const i64 i = x * vo + j;
        const double ap = gap(energy, occ, virt, j) * p[i] - 0.5 * hybrid * k[i];
        k[i] = ap;
        a[0] += p[i] * ap;
      }, dots->pap);
      reduce_rows_tiled_k<2>(dev, 3, vo, [=] __device__(i64 x, i64 j, double* a) {
        const i64 i = x * vo + j;
        const double rz = dots->sums[prev][2 * x + 1], pap = dots->pap[x];
        double ri = r[i];
        if (rz > 0 && pap > 0) {
          const double alpha = rz / pap;
          du[i] += alpha * p[i];
          ri -= alpha * k[i];
          r[i] = ri;
          const double z = ri / gap(energy, occ, virt, j);
          factors[i] = z;
          a[1] += ri * z;
        }
        a[0] += ri * ri;
      }, dots->sums[next]);

      Dots host;
      dev.download(&host, dots, sizeof(host));
      bool active = false;
      for (int x = 0; x < 3; ++x) {
        if (!cycle) inner_bb[x] = host.sums[prev][2 * x];
        active |= host.sums[prev][2 * x + 1] > 0 && host.pap[x] > 0;
      }
      if (!active || cycle + 1 == max_cycle || worst_relative(host.sums[next], inner_bb) < inner) {
        if (outer) *relative = worst_relative(host.sums[next], bb);
        break;
      }
      // Inexact Krylov relaxation (Simoncini & Szyld, SIAM J. Sci.
      // Comput. 25, 454–477, 2003): the absolute error of the product
      // shrinks with the correction. Only after FP64 replacement, use
      // tensor products within one decade of the requested tolerance on
      // all axes. Reconsider after each step; later restarts stay FP32.
      if (outer == 1 && predictor == CphfProduct::Tf32 && replacement == CphfProduct::Double)
        product = worst_relative(host.sums[next], bb) < 10 * tol ? CphfProduct::Tf32 : CphfProduct::Single;
      parallel_for(dev, 3 * vo, [=] __device__(i64 i) {
        const i64 x = i / vo;
        const double rz = dots->sums[prev][2 * x + 1];
        const bool active_x = rz > 0 && dots->pap[x] > 0;
        p[i] = active_x ? factors[i] + (dots->sums[next][2 * x + 1] / rz) * p[i] : 0.0;
      });
    }

    if (!outer) {
      // Recompute the first residual, optionally using double K. Later solves
      // already return r_in = r - A du, so need no extra exchange application.
      project(u, replacement);
      reduce_rows_tiled_k<2>(dev, 3, vo, [=] __device__(i64 x, i64 j, double* a) {
        const i64 i = x * vo + j;
        const double au = gap(energy, occ, virt, j) * u[i] - 0.5 * hybrid * k[i];
        const double ri = rhs[i] - au;
        r[i] = ri;
        a[0] += ri * ri;
        a[1] += rhs[i] * rhs[i];
      }, dots->sums[0]);
      double norms[6];
      dev.download(norms, dots->sums[0], sizeof(norms));
      for (int x = 0; x < 3; ++x) bb[x] = norms[2 * x + 1];
      *relative = worst_relative(norms, bb);
    } else {
      parallel_for(dev, 3 * vo, [=] __device__(i64 i) { u[i] += du[i]; });
    }
    if (*relative < tol || max_cycle <= 0) break;
  }
  return iterations;
}

}  // namespace ldft::gto
