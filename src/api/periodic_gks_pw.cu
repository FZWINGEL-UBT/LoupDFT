#include "api/periodic_gks_pw.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "api/system.hpp"
#include "api/tenxc_local.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "operators/periodic_exchange.hpp"
#include "solvers/lobpcg.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

GksResult periodic_gks_pw(System& s, c64* psi, const std::array<int, 3>& mesh, int nocc, int max_iter,
                          double etol, double gtol) {
  Device& dev = *s.dev;
  Arena& ar = dev.arena();
  ArenaScope scope(ar);
  TenXcLocalOperator local(s);
  Hamiltonian& ham = local.ham();
  const int nk = ham.nks(), nb = s.nbands, npw = ham.basis().npw_pad();
  const bool real = ham.basis().gamma_half();
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb, len = nk * sx;
  const std::size_t bytes = len * sizeof(c64);
  LDFT_REQUIRE((ar.capacity() - ar.used()) / bytes >= WaveBlocks::kCount + 2,
               "TenXC PW: insufficient space for private wave blocks; increase arena_mb at system setup");
  WaveBlocks blocks(dev, len);
  Lobpcg<double> solver(dev, ham, nb, blocks);
  c64* hpsi = ar.alloc<c64>(len);
  c64* kpsi = ar.alloc<c64>(len);
  c64* gram = ar.alloc<c64>(nk * sg);
  constexpr c64 one{1., 0.}, zero{0., 0.}, minus{-1., 0.};

  // Y <- beta Y + alpha A (B^H X). A and B have rank columns in the full band stride;
  // X and Y may be the leading columns of a larger block (damping), or packed (LOBPCG).
  auto project = [&](const c64* a, const c64* b, int rank, const c64* x, c64* y, int width,
                     i64 stride, double alpha, double beta) {
    wave_gemm(dev, real, 'C', 'N', rank, width, npw, one, b, npw, sx, x, npw, stride, zero, gram, rank, sg, nk);
    wave_gemm(dev, real, 'N', 'N', npw, width, rank, c64{alpha, 0.}, a, npw, sx, gram, rank, sg,
              c64{beta, 0.}, y, npw, stride, nk);
  };

  const c64* parent = s.davidson->psi();
  gks_check_basis(s, parent);
  dev.copy(solver.psi(), parent, bytes);
  const i64 so = static_cast<i64>(nocc) * npw;
  // Hu, Lin & Yang, JCTC 13, 5458 (2017), arXiv:1708.06485, doi:10.1021/acs.jctc.7b00892:
  // P Q represents an occupied space in a fixed gauge (here Q is the parent's occupied block).
  // We mix the fixed-point outputs P_out Q using (P_out - P_in) Q, NOT the projected
  // commutator. The small band-space calculation instead mixes the Fock matrices.
  auto image = [&](const c64* orbitals, c64* out) {
    wave_gemm(dev, real, 'C', 'N', nocc, nocc, npw, one, orbitals, npw, sx, parent, npw, sx,
              zero, gram, nocc, sg, nk);
    wave_gemm(dev, real, 'N', 'N', npw, nocc, nocc, one, orbitals, npw, sx, gram, nocc, sg,
              zero, out, npw, so, nk);
  };
  auto set_occupied = [&](c64* x, const c64* packed) {
    parallel_for(dev, nk * so, [=] __device__(i64 i) { x[i / so * sx + i % so] = packed[i]; });
    // Ordered QR also projects the fresh virtuals against this determinant.
    orthonormalize(dev, x, nk, nb, npw, real);
  };
  // Each pair of packed images shares at most half the remaining scratch with all
  // other history entries. If two pairs do not fit, use the unextrapolated Ritz step.
  const int capacity = std::min<std::size_t>(GksPulay::history, (ar.capacity() - ar.used()) / (4 * nk * so * sizeof(c64)));
  std::optional<GksPulay> pulay;
  if (capacity >= 2) pulay.emplace(ar, nk * so, capacity);
  const c64* unmixed = nullptr;
  std::vector<double> occupied(static_cast<i64>(nk) * nb);
  for (int k = 0; k < nk; ++k) std::fill_n(occupied.data() + static_cast<i64>(k) * nb, nocc, 1.);
  GksResult r{};
  double previous = 0.;
  for (int it = 1; it <= max_iter; ++it) {
    c64* x = solver.psi();  // the solver rotates its block pointers
    const auto exx = gks_apply(s, local, mesh, nocc, x, hpsi, false, r, kpsi);
    r.iterations = it;
    r.last_de = it == 1 ? 0. : r.e_scf - previous;
    LDFT_REQUIRE(std::isfinite(r.e_scf), "TenXC PW: nonfinite reference energy");
    const double roundoff = 64. * std::numeric_limits<double>::epsilon() * (1. + std::abs(previous));
    if (r.last_de > roundoff) {
      // An uphill extrapolate need not even point downhill. Restart from its
      // unextrapolated Ritz proposal before considering a shorter step.
      if (pulay) pulay->reset();
      if (unmixed) {
        set_occupied(x, unmixed);
        unmixed = nullptr;
        continue;
      }
      // Backtrack uphill proposals along the occupied subspace, not phase-dependent columns.
      // (I + P_old)/2 halves the tangent of each principal angle to the old occupied space.
      // Ordered QR retracts it and projects the fresh empty vectors against the damped ones.
      project(psi, psi, nocc, x, x, nocc, sx, .5, .5);
      orthonormalize(dev, x, nk, nb, npw, real);
      continue;
    }

    // No compressed operator enters either stopping test. The previous state can now be
    // discarded: use its buffer as residual scratch, then preserve this accepted state.
    gks_residuals(s, nocc, x, hpsi, r, psi);
    dev.copy(psi, x, bytes);
    if (it > 1 && std::abs(r.last_de) <= etol && r.full_residual <= gtol && r.virtual_residual <= gtol) {
      gks_finish(s, local, mesh, nocc, psi, hpsi, r);
      return r;
    }
    if (it == max_iter) break;
    previous = r.e_scf;
    unmixed = nullptr;

    // The frozen problem only proposes a step. Tighten with the exact residuals; even if
    // the inner iteration budget is exhausted the next step must pass the exact tests above.
    EigenOptions opt;
    // Match the insulating SCF preconditioner, including the mean kinetic-density field.
    if (s.params.scf.precond) opt.precond_eta = s.params.scf.precond_eta;
    const double error = std::min(r.full_residual, r.virtual_residual);
    opt.tol = std::min(1.e-3, .1 * std::max(gtol, error) / std::sqrt(double(nb)));

    // ACE interpolates on X, not on the search directions. Use it during occupied
    // optimization, then resolve the virtual boundary with exact exchange once
    // the occupied determinant itself passes the full plane-wave residual gate.
    if (r.full_residual <= gtol) {
      WaveFft& wf = s.wfft_w ? *s.wfft_w : (real ? *s.wfft_g : *s.wfft);
      // With P = psi_o psi_o^H and R = (I-P) H psi_o, removing R psi_o^H + psi_o R^H
      // gives PHP + (I-P)H(I-P), without an artificial level shift.
      project(psi, psi, nocc, hpsi, hpsi, nocc, sx, -1., 1.);
      // LOBPCG first applies H to the starting block after QR, then to search
      // directions. QR preserves span(psi), so K X = (K psi)(psi^H X) on the first
      // block, including its zero mode. Block pointers rotate and do not identify X.
      bool initial = true;
      solver.solve_with_extra(opt, [&](const c64* v, c64* hv, int width) {
        const i64 sv = static_cast<i64>(width) * npw;
        if (initial) {
          LDFT_REQUIRE(width == nb, "TenXC PW: expected a full initial Ritz block");
          project(kpsi, psi, nb, v, hv, width, sv, 1., 1.);
          initial = false;
        } else {
          add_exchange_trials(dev, wf, *s.basis, psi, nb, nocc, v, width, .42, s.params.rho_real_fft != 0, hv);
          project(psi, psi, nocc, v, hv, width, sv, -exx.chi_lr, 1.);
        }
        project(hpsi, psi, nocc, v, hv, width, sv, -1., 1.);
        project(psi, hpsi, nocc, v, hv, width, sv, -1., 1.);
      }, nocc);
      // Keep the accepted occupied columns bit for bit; re-QR only the projected
      // virtuals. Reuse the consumed action as a packed block for the QR.
      c64* y = solver.psi();
      const i64 sv = sx - so;
      parallel_for(dev, nk * sv, [=] __device__(i64 i) { hpsi[i] = y[i / sv * sx + so + i % sv]; });
      project(psi, psi, nocc, hpsi, hpsi, nb - nocc, sv, -1., 1.);
      orthonormalize(dev, hpsi, nk, nb - nocc, npw, real);
      parallel_for(dev, len, [=] __device__(i64 i) {
        const i64 j = i % sx;
        y[i] = j < so ? psi[i] : hpsi[i / sx * sv + j - so];
      });
      continue;
    }

    // Lin Lin, Adaptively Compressed Exchange Operator, JCTC 12, 2242 (2016), Sec. 2,
    // doi:10.1021/acs.jctc.6b00092. Include *all* retained columns when -psi^H K psi is
    // strictly positive definite; when high virtual bands fall into the numerical nullspace
    // of K_LR (e.g. nb >> nocc), fall back to rank-revealing eigendecomposed ACE so large
    // virtual spaces never crash Cholesky.
    const double chi = std::min(exx.chi_lr, 0.);
    if (chi != 0.) {
      parallel_for(dev, len, [=] __device__(i64 i) {
        if ((i / npw) % nb < nocc) kpsi[i] = kpsi[i] + psi[i] * chi;
      });
    }
    // D = K psi, M = -psi^H D. Fast path: Cholesky R^H R = M, B = D R^-1 => -B B^H psi = D.
    wave_gemm(dev, real, 'C', 'N', nb, nb, npw, minus, psi, npw, sx, kpsi, npw, sx, zero, gram, nb, sg, nk);
    const int bad = potrf_batched(dev, gram, nb, nk);
    if (!bad) {
      trsm_right_upper_batched(dev, gram, nb, nb, sg, kpsi, npw, npw, sx, nk);
    } else {
      // Rank-revealing ACE fallback: M = V diag(lam) V^H, W = V diag(lam > tol ? 1/sqrt(lam) : 0),
      // B = (K psi) W => -B B^H = K_ACE on the numerically active span of K_LR.
      ArenaScope ace_scope(ar);
      wave_gemm(dev, real, 'C', 'N', nb, nb, npw, minus, psi, npw, sx, kpsi, npw, sx, zero, gram, nb, sg, nk);
      parallel_for(dev, nk * sg, [=] __device__(i64 i) {
        const i64 j = i / sg * sg + (i % nb) * nb + (i % sg) / nb;
        if (i <= j) {
          const c64 a = (gram[i] + conj(gram[j])) * 0.5;
          gram[i] = a;
          gram[j] = conj(a);
        }
      });
      double* evals = ar.alloc<double>(static_cast<i64>(nk) * nb);
      heev_batched(dev, gram, nb, evals, nk, real);
      parallel_for(dev, nk * sg, [=] __device__(i64 i) {
        const i64 k = i / sg;
        const i64 col = (i % sg) / nb;
        const double lmax = evals[k * nb + nb - 1];
        const double tol = 1.0e-12 * (lmax > 1.0 ? lmax : 1.0);
        const double lam = evals[k * nb + col];
        gram[i] = lam > tol ? gram[i] * rsqrt(lam) : c64{0.0, 0.0};
      });
      c64* ace_b = ar.alloc<c64>(len);
      wave_gemm(dev, real, 'N', 'N', npw, nb, nb, one, kpsi, npw, sx, gram, nb, sg, zero, ace_b, npw, sx, nk);
      dev.copy(kpsi, ace_b, bytes);
    }

    // The ACE step only optimizes the determinant. Keep all Ritz columns and the first
    // two empty search directions, but don't chase an unresolved virtual cluster here.
    opt.nconv = nocc;
    opt.weights = &occupied;
    opt.shrink = true;
    solver.solve_with_extra(opt, [&](const c64* v, c64* hv, int width) {
      const i64 stride = static_cast<i64>(width) * npw;
      project(kpsi, kpsi, nb, v, hv, width, stride, -1., 1.);
      if (chi != 0.) project(psi, psi, nocc, v, hv, width, stride, -chi, 1.);
    });
    if (pulay) {
      c64* value = pulay->value();
      c64* error_image = pulay->error();
      image(solver.psi(), value);
      image(psi, error_image);
      parallel_for(dev, nk * so, [=] __device__(i64 i) { error_image[i] = value[i] - error_image[i]; });
      if (pulay->mix(dev, hpsi)) {
        unmixed = value;
        set_occupied(solver.psi(), hpsi);
      }
    }
  }
  LDFT_FAIL("TenXC PW: orbital SCF did not converge in " << max_iter << " evaluations (dE=" << r.last_de
            << ", last accepted occupied residual=" << r.full_residual << ", virtual residual="
            << r.virtual_residual << " Ha)");
}

}  // namespace ldft
