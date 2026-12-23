// Layer 3: GIAO magnetic response (Wolinski, Hinton & Pulay, JACS 112, 8251-8260, 1990).
// Three independent preconditioned CG recurrences (Hestenes & Stiefel, J. Res. NBS 49,
// 409-436, 1952), sharing the exchange build but not the step lengths.
#include "operators/gto_cphf.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/parallel_for.cuh"
#include "loupdft_gto.h"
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
    // A homogeneous direction is solved by zero; never discard an invalid
    // or nonzero residual just because the RHS norm vanished.
    if (bb[x] == 0. && rr[2 * x] == 0.) continue;
    if (!(bb[x] > 0.) || !std::isfinite(bb[x])) return std::numeric_limits<double>::infinity();
    const double rel = std::sqrt(rr[2 * x]) / std::sqrt(bb[x]);
    if (!std::isfinite(rel)) return rel;
    worst = std::max(worst, rel);
  }
  return worst;
}

// The independent imaginary orbital coordinates here are U_ai, not 2 U_ai:
// a spin pair contributes 2 (ea-ei) U_ai^2 to the energy. Thus the solver
// represents E''/4. Absorb sqrt(w)/2 into the real vertex adjoint H so both
// the Hessian and the field source have the same normalization.
//
// For triangle t, O and V are the occupied and virtual values at its vertices.
// (sqrt(w)/2 J u)_t = sum_{p in t,i} H_ip (u^T V)_ip. Store just H and V,
// never the ntriangle x (occ*virt) rotation Jacobian.
struct LoopProjection {
  int points, occ, virt;
  double *h, *v;
};

// Replace dpsi by H times the three directional loop derivatives, then apply
// V to return to rotation space. dpsi has three (occ x points) blocks.
void loop_pullback(Device& dev, LoopProjection loop, double* dpsi, double alpha, double beta, double* out) {
  const int m = loop.points, o = loop.occ, v = loop.virt;
  const i64 om = i64(o) * m, width = 3LL * o;
  const double* h = loop.h;
  double* dl = dev.arena().alloc<double>(m);  // 3 fields x (m/3) triangles
  reduce_rows(dev, m, width, [=] __device__(i64 row, i64 j) {
    const i64 index = row * width + j;
    return h[index % om] * dpsi[index];
  }, dl);
  parallel_for(dev, 3 * om, [=] __device__(i64 i) { dpsi[i] = h[i % om] * dl[i / width]; });
  gemm_batched(dev, 'N', 'T', v, o, m, alpha, loop.v, v, 0, dpsi, o, om, beta, out, v, i64(v) * o, 3);
}

LoopProjection setup_loops(Device& dev, int n, int o, const double* coeff, const ldft_gto_loop& loops,
                           const double* left, double* rhs) {
  LDFT_REQUIRE(loops.count > 0 && loops.count <= std::numeric_limits<int>::max() / 3 &&
               loops.points && loops.centres && loops.ao && loops.weights && left &&
               loops.density_floor > 0 && std::isfinite(loops.density_floor), "gto: invalid GIAO loop collocation");
  for (int t = 0; t < loops.count; ++t)
    LDFT_REQUIRE(loops.weights[t] >= 0 && std::isfinite(loops.weights[t]), "gto: invalid GIAO loop weight");
  Arena& ar = dev.arena();
  const int m = 3 * loops.count, v = n - o;
  const i64 om = i64(o) * m, nm = i64(n) * m, no = i64(n) * o;
  double* h = ar.alloc<double>(om);
  double* virt = ar.alloc<double>(i64(v) * m);
  LoopProjection loop{m, o, v, h, virt};
  ArenaScope setup(ar);
  double* ao = ar.alloc<double>(nm);
  dev.upload(ao, loops.ao, nm * sizeof(double));
  gemm_batched(dev, 'T', 'T', v, m, n, 1., coeff + no, n, 0, ao, m, 0, 0., virt, v, 0, 1);
  {
    ArenaScope links(ar);
    double* occ = ar.alloc<double>(om);
    double* weights = ar.alloc<double>(loops.count);
    double* gram = ar.alloc<double>(2LL * m);
    dev.upload(weights, loops.weights, loops.count * sizeof(double));
    gemm_batched(dev, 'T', 'T', o, m, n, 1., coeff, n, 0, ao, m, 0, 0., occ, o, 0, 1);
    // One-spin gamma_ab = O_a.O_b. Its three real links and three densities
    // are sufficient even for London orbitals; d(rho) multiplies a zero loop.
    reduce_rows_k<6>(dev, loops.count, o, [=] __device__(i64 t, i64 i, double* a) {
      const double* p = occ + t * 3 * o + i;
      const double x = p[0], y = p[o], z = p[2 * o];
      a[0] += x * y; a[1] += y * z; a[2] += z * x;
      a[3] += x * x; a[4] += y * y; a[5] += z * z;
    }, gram);
    const double floor = loops.density_floor;
    parallel_for(dev, om / 3, [=] __device__(i64 j) {
      const i64 t = j / o, idx = t * 3 * o + j % o;
      const double* g = gram + 6 * t;
      const double s = .5 * sqrt(weights[t]) / ((g[3] + floor) * (g[4] + floor) * (g[5] + floor));
      const double x = occ[idx], y = occ[idx + o], z = occ[idx + 2 * o];
      h[idx] = s * g[1] * (g[2] * y - g[0] * z);
      h[idx + o] = s * g[2] * (g[0] * z - g[1] * x);
      h[idx + 2 * o] = s * g[0] * (g[1] * x - g[2] * y);
    });
  }
  double* dpsi = ar.alloc<double>(3 * om);
  {
    ArenaScope field(ar);
    double* dl = ar.alloc<double>(3 * no);
    double* centres = ar.alloc<double>(3LL * n);
    double* points = ar.alloc<double>(3LL * m);
    double* phase = ar.alloc<double>(nm);
    dev.upload(dl, left, 3 * no * sizeof(double));
    dev.upload(centres, loops.centres, 3LL * n * sizeof(double));
    dev.upload(points, loops.points, 3LL * m * sizeof(double));
    // London (J. Phys. Radium 8, 397, 1937), with the symmetric metric
    // connection -Co S1_oo/2. left is the spin-pair factor, hence the 1/2.
    gemm_batched(dev, 'N', 'T', o, m, n, .5, dl, o, no, ao, m, 0, 0., dpsi, o, om, 3);
    for (int x = 0; x < 3; ++x) {
      const int y = (x + 1) % 3, z = (x + 2) % 3;
      parallel_for(dev, nm, [=] __device__(i64 i) {
        const double* r = points + 3 * (i % m);
        const double* c = centres + 3 * (i / m);
        phase[i] = -.5 * (c[y] * r[z] - c[z] * r[y]) * ao[i];
      });
      gemm_batched(dev, 'T', 'T', o, m, n, 1., coeff, n, 0, phase, m, 0, 1., dpsi + x * om, o, 0, 1);
    }
  }
  loop_pullback(dev, loop, dpsi, -1., 1., rhs);  // rhs -= J^T W b / 4
  return loop;
}

}  // namespace

int cphf_solve(Device& dev, int n, int occ, const double* coeff, const double* energy, double* rhs,
               double hybrid, double tol, int max_cycle, CphfProduct predictor, CphfProduct replacement,
               const std::function<void(const double*, double*, CphfProduct)>& exchange, double* u, double* relative,
               const ldft_gto_loop* loops, const double* left) {
  const int virt = n - occ;
  const i64 nn = i64(n) * n, no = i64(n) * occ, vo = i64(virt) * occ;
  *relative = 0.0;
  if (!vo) return 0;
  if (occ == 1) loops = nullptr;  // A rank-one cyclic product is real at every field.
  if (!loops && hybrid == 0.0) {
    parallel_for(dev, 3 * vo, [=] __device__(i64 i) { u[i] = rhs[i] / gap(energy, occ, virt, i % vo); });
    return 0;
  }

  Arena& arena = dev.arena();
  ArenaScope scope(arena);
  const auto loop = loops ? setup_loops(dev, n, occ, coeff, *loops, left, rhs) : LoopProjection{};
  const double k_scale = loops ? 1. : -.5 * hybrid;
  double* k = arena.alloc<double>(3 * (hybrid ? nn : vo));
  double* factors = arena.alloc<double>(3 * no);
  double* p = arena.alloc<double>(3 * vo);
  double* r = arena.alloc<double>(3 * vo);
  Dots* dots = arena.alloc<Dots>(1);
  const double* cv = coeff + no;
  // D1 = X Co^T - Co X^T, X = 2 Cv p. Contract K with Co first. Once K Co
  // is in factors, the projection fits at the front of K itself.
  auto project = [&](const double* v, CphfProduct precision) {
    if (hybrid) {
      gemm_batched(dev, 'N', 'N', n, occ, virt, 2.0, cv, n, 0, v, virt, vo, 0.0, factors, n, no, 3);
      {
        ArenaScope scratch(arena);
        exchange(factors, k, precision);
      }
      gemm_batched(dev, 'N', 'N', n, occ, n, 1.0, k, n, nn, coeff, n, 0, 0.0, factors, n, no, 3);
      gemm_batched(dev, 'T', 'N', virt, occ, n, 1.0, cv, n, 0, factors, n, no, 0.0, k, virt, vo, 3);
    }
    if (loops) {
      ArenaScope scratch(arena);
      const i64 om = i64(occ) * loop.points;
      double* dpsi = arena.alloc<double>(3 * om);
      gemm_batched(dev, 'T', 'N', occ, loop.points, virt, 1., v, virt, vo, loop.v, virt, 0, 0., dpsi, occ, om, 3);
      loop_pullback(dev, loop, dpsi, 1., -.5 * hybrid, k);
    }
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
      // A p = gap p - ax/2 Cv^T K[D1] Co + J^T W J p/4. Reuse K for Ap and
      // factors for the preconditioned residual until the next projection.
      reduce_rows_tiled_k<1>(dev, 3, vo, [=] __device__(i64 x, i64 j, double* a) {
        const i64 i = x * vo + j;
        const double ap = gap(energy, occ, virt, j) * p[i] + k_scale * k[i];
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

    if (outer) parallel_for(dev, 3 * vo, [=] __device__(i64 i) { u[i] += du[i]; });
    if (!outer || loops) {
      // Check the full coupled residual after each loop refinement. The
      // unmodified path still replaces only its first residual.
      project(u, replacement);
      reduce_rows_tiled_k<2>(dev, 3, vo, [=] __device__(i64 x, i64 j, double* a) {
        const i64 i = x * vo + j;
        const double au = gap(energy, occ, virt, j) * u[i] + k_scale * k[i];
        const double ri = rhs[i] - au;
        r[i] = ri;
        a[0] += ri * ri;
        a[1] += rhs[i] * rhs[i];
      }, dots->sums[0]);
      double norms[6];
      dev.download(norms, dots->sums[0], sizeof(norms));
      for (int x = 0; x < 3; ++x) bb[x] = norms[2 * x + 1];
      *relative = worst_relative(norms, bb);
    }
    if (*relative < tol || max_cycle <= 0) break;
  }
  return iterations;
}

}  // namespace ldft::gto
