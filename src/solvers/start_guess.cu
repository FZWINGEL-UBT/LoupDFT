#include "solvers/start_guess.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/radial_table.hpp"
#include "numerics/special.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

namespace {

// One atom-centred trial function: a radial table of the species' atomic orbitals (or, table < 0, a
// Gaussian) times the real harmonic lm.
struct TrialChannel {
  i32 atom, table, l, lm;
};

LDFT_HD inline unsigned hash32(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  return x ^ (x >> 16);
}

}  // namespace

StartGuess start_guess(Device& dev, Hamiltonian& ham, const AtomList& atoms, const SpeciesTables& tables, int nb,
                       unsigned seed, StartGuess mode, c32* out) {
  if (mode == StartGuess::Random || ham.has_overlap()) return StartGuess::Random;
  const PwBasis& basis = ham.basis();
  const int nk = basis.nk(), nks = ham.nks(), npw = basis.npw_pad();
  const bool real = basis.gamma_half();
  int npw_min = npw;
  for (int ik = 0; ik < nk; ++ik) npw_min = std::min(npw_min, basis.sphere(ik).n());
  // independent functions the smallest sphere holds: half of them at most go into a trial space
  const int room = (real ? 2 * npw_min - 1 : npw_min) / 2;
  if (nb > room) return StartGuess::Random;

  std::vector<TrialChannel> ch;
  if (mode != StartGuess::Kinetic) {
    const int ntab = tables.wfc_offset(tables.nspecies());
    std::vector<BetaView> host(ntab);
    if (ntab) dev.download(host.data(), tables.d_wfcs(), static_cast<std::size_t>(ntab) * sizeof(BetaView));
    for (int a = 0; a < atoms.natoms(); ++a) {
      const int sp = atoms.species()[a], lo = tables.wfc_offset(sp), hi = tables.wfc_offset(sp + 1);
      for (int t = lo; t < hi; ++t) {
        const int l = host[t].l;
        if (l < 0 || l > 3) continue;
        for (int m = -l; m <= l; ++m) ch.push_back({a, t, l, lm_index(l, m)});
      }
      if (lo == hi)  // a file without atomic orbitals: s and p Gaussians
        for (int l = 0; l <= 1; ++l)
          for (int m = -l; m <= l; ++m) ch.push_back({a, -1, l, lm_index(l, m)});
    }
  }
  int nc = static_cast<int>(ch.size());
  int ntrial = mode == StartGuess::Atomic ? std::max(nb, nc) : mode == StartGuess::Mixed ? nc + nb : nb;
  if (mode == StartGuess::Mixed) ntrial = std::max(nb, std::min(ntrial, 2 * nb));
  Arena& ar = dev.arena();
  if (ntrial > nb) {
    // the Ritz step: the trial block, H of it, the projectors' scratch for that many bands, the small problem
    const double nvec = static_cast<double>(nks) * ntrial;
    const double bytes = nvec * npw * 16.0 + nvec * ham.nonlocal().nproj() * 48.0 + nvec * ntrial * 48.0 + 64e6;
    if (nc > 2 * nb || ntrial > room || bytes > 0.9 * static_cast<double>(ar.capacity() - ar.used())) {
      mode = StartGuess::Kinetic;
      ch.clear();
      nc = 0;
      ntrial = nb;
    }
  }
  nc = std::min(nc, ntrial);

  ArenaScope scope(ar);
  TrialChannel* d_ch = ar.alloc<TrialChannel>(std::max(nc, 1));
  if (nc) dev.upload(d_ch, ch.data(), static_cast<std::size_t>(nc) * sizeof(TrialChannel));
  const BetaView* wfcs = tables.d_wfcs();
  const double* kpg = basis.d_kpg();
  const double* kin = basis.d_kin();
  const i32* fidx = basis.d_fft_index();
  const double* cart = atoms.d_cart();
  const i64 total = static_cast<i64>(nks) * ntrial * npw;
  const bool direct = ntrial == nb;  // no Ritz step: the trial functions are the start
  c32* trial = direct ? out : ar.alloc<c32>(total);
  const double noise = 0.005 / std::sqrt(static_cast<double>(npw));
  parallel_for(dev, total, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw), b = static_cast<int>((i / npw) % ntrial);
    const int ik = static_cast<int>((i / npw / ntrial) % nk);
    const i64 row = static_cast<i64>(ik) * npw + g;
    if (fidx[row] < 0) {
      trial[i] = c32{0, 0};
      return;
    }
    const double t = kin[row];
    // a small dense perturbation: every start reaches the whole basis, and equal trial functions differ
    const unsigned counter = static_cast<unsigned>(i) + seed * 747796405U;
    const double amp = noise / (1.0 + t);
    double re = amp * (hash32(counter) / 2147483648.0 - 1.0);
    double im = amp * (hash32(counter ^ 0x9e3779b9U) / 2147483648.0 - 1.0);
    if (b < nc) {
      // f(|q|) R_lm(q) / |q|^l exp(-i q.R) (-i)^l, q = k + G
      const TrialChannel c = d_ch[b];
      const double qx = kpg[3 * row], qy = kpg[3 * row + 1], qz = kpg[3 * row + 2], q = sqrt(2.0 * t);
      double y[16];
      solid_harmonics(c.l, qx, qy, qz, y);
      double u = y[c.lm];
      if (c.table >= 0) {
        if (q > 1e-12)
          for (int j = 0; j < c.l; ++j) u /= q;
        u *= table_eval(wfcs[c.table].table, q);
      } else {
        u *= exp(-0.85 * t);
      }
      const double phase =
          -(qx * cart[3 * c.atom] + qy * cart[3 * c.atom + 1] + qz * cart[3 * c.atom + 2]) - 1.57079632679489662 * c.l;
      double sn, cs;
      sincos(phase, &sn, &cs);
      if (real && g > 0) u *= 1.4142135623730951;  // the half sphere's scaling
      re += u * cs;
      im += u * sn;
    } else {
      // plane wave number j of this k-point; real wavefunctions: the constant, then cosine and sine pairs
      const int j = b - nc;
      if (!real) {
        if (g == j) re += 1.0;
      } else if (g == (j + 1) / 2) {
        if (j != 0 && !(j & 1)) im += 1.0;
        else re += 1.0;
      }
    }
    trial[i] = c32{static_cast<float>(re), static_cast<float>(real && g == 0 ? 0.0 : im)};
  });
  if (direct) return mode;

  // the lowest Ritz vectors of the first Hamiltonian in the trial space
  orthonormalize(dev, trial, nks, ntrial, npw, real);
  c32* hx = ar.alloc<c32>(total);
  ham.apply(trial, hx, ntrial);
  const i64 stride = static_cast<i64>(npw) * ntrial, small = static_cast<i64>(ntrial) * ntrial;
  c32* proj = ar.alloc<c32>(nks * small);
  wave_gemm(dev, real, 'C', 'N', ntrial, ntrial, npw, c32{1, 0}, trial, npw, stride, hx, npw, stride, c32{0, 0}, proj,
            ntrial, small, nks);
  double* eig = ar.alloc<double>(static_cast<i64>(nks) * ntrial);
  if (real) {
    syev_single_batched(dev, proj, ntrial, eig, nks);
  } else {
    c64* p64 = promoted(dev, proj, nks * small);
    heev_batched(dev, p64, ntrial, eig, nks);
    demote(dev, p64, proj, nks * small);
  }
  wave_gemm(dev, real, 'N', 'N', npw, nb, ntrial, c32{1, 0}, trial, npw, stride, proj, ntrial, small, c32{0, 0}, out, npw,
            static_cast<i64>(nb) * npw, nks);
  dev.sync();
  return mode;
}

}  // namespace ldft
