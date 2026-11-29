#include "operators/ortho_atomic.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"

namespace ldft {
namespace {

// every atomic wavefunction of non-negative occupation, species by species (Quantum ESPRESSO's natomwfc)
std::vector<std::vector<ProjectorChannel>> atomic_channels(const SpeciesTables& tables,
                                                           const std::vector<Species>& species) {
  std::vector<std::vector<ProjectorChannel>> ch(species.size());
  for (std::size_t s = 0; s < species.size(); ++s)
    for (std::size_t w = 0; w < species[s].wfcs.size(); ++w)
      if (species[s].wfcs[w].occupation >= 0.0)
        ch[s].push_back({tables.wfc_offset(static_cast<int>(s)) + static_cast<int>(w), species[s].wfcs[w].l});
  return ch;
}

}  // namespace

OrthoAtomic::OrthoAtomic(Device& dev, const PwBasis& basis, const SpeciesTables& tables,
                         const std::vector<Species>& species, const AtomList& atoms, const std::vector<int>& shell)
    : dev_(dev), basis_(basis), all_(dev, basis, tables.d_wfcs(), atomic_channels(tables, species), atoms, 1, false) {
  LDFT_REQUIRE(shell.size() == species.size(), "one Hubbard shell entry per species");
  m_ = all_.nproj();
  for (int a = 0; a < atoms.natoms(); ++a) {
    const int s = atoms.species()[a];
    if (shell[s] < 0) continue;
    const Species& sp = species[s];
    LDFT_REQUIRE(sp.wfcs[shell[s]].occupation >= 0.0,
                 "ortho-atomic Hubbard projectors: the shell " << sp.wfcs[shell[s]].label << " of species " << s
                                                               << " has a negative occupation in the file");
    // the shell's place among the atom's columns of Phi
    int local = 0;
    for (int w = 0; w < shell[s]; ++w)
      if (sp.wfcs[w].occupation >= 0.0) local += 2 * sp.wfcs[w].l + 1;
    for (int m = 0; m < 2 * sp.wfcs[shell[s]].l + 1; ++m) hub_col_.push_back(all_.atom_offset()[a] + local + m);
  }
  nh_ = static_cast<int>(hub_col_.size());
  LDFT_REQUIRE(nh_ > 0, "ortho-atomic Hubbard projectors: no atom carries a Hubbard shell");
  const int nk = basis_.nk();
  Arena& ar = dev_.arena();
  d_hub_col_ = ar.alloc<i32>(nh_);
  std::vector<i32> hc(hub_col_.begin(), hub_col_.end());
  dev_.upload(d_hub_col_, hc.data(), hc.size() * sizeof(i32));
  d_u_ = ar.alloc<c64>(static_cast<i64>(nk) * m_ * m_);
  d_lam_ = ar.alloc<double>(static_cast<i64>(nk) * m_);
  d_xr_ = ar.alloc<c64>(static_cast<i64>(nk) * nh_ * m_);
}

void OrthoAtomic::set_overlap(const NonlocalProjectors* beta) {
  if (!beta || beta->nproj() == 0 || !beta->has_overlap()) {
    beta_ = nullptr;
    return;
  }
  LDFT_REQUIRE(&beta->basis() == &basis_, "the overlap's projectors live on another basis");
  beta_ = beta;
  const i64 nk = basis_.nk();
  if (!d_sphi_) d_sphi_ = dev_.arena().alloc<c64>(nk * m_ * basis_.npw_pad());
  if (!d_c1_) d_c1_ = dev_.arena().alloc<c64>(nk * m_ * beta->nproj());
}

void OrthoAtomic::build(const AtomList& atoms, NonlocalProjectors& hub) {
  ScopedTimer timer(dev_, "ortho-atomic projectors");
  LDFT_REQUIRE(hub.nproj() == nh_ && &hub.basis() == &basis_, "ortho-atomic: not the Hubbard set of these shells");
  all_.update(atoms);
  const int nk = basis_.nk(), npw = basis_.npw_pad(), M = m_, nh = nh_;
  const bool real = basis_.gamma_half();
  const i64 st = static_cast<i64>(M) * npw, mm = static_cast<i64>(M) * M, shm = static_cast<i64>(nh) * M;
  const c64 one{1.0, 0.0}, zero{0.0, 0.0};
  const c64* phi = all_.d_table();
  const c64* sphi = phi;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  if (beta_) {
    // S Phi = Phi + B (q B^H Phi)
    const int nb = beta_->nproj();
    const i64 sbm = static_cast<i64>(nb) * M;
    c64* bphi = ar.alloc<c64>(nk * sbm);
    wave_gemm(dev_, real, 'C', 'N', nb, M, npw, one, beta_->d_table(), npw, beta_->table_stride(), phi, npw, st, zero,
              bphi, nb, sbm, nk);
    beta_->apply_q(bphi, d_c1_, static_cast<i64>(nk) * M, M);
    dev_.copy(d_sphi_, phi, static_cast<std::size_t>(nk) * st * sizeof(c64));
    wave_gemm(dev_, real, 'N', 'N', npw, M, nb, one, beta_->d_table(), npw, beta_->table_stride(), d_c1_, nb, sbm, one,
              d_sphi_, npw, st, nk);
    sphi = d_sphi_;
  }
  // O = Phi^H S Phi = U diag(lam) U^H
  wave_gemm(dev_, real, 'C', 'N', M, M, npw, one, phi, npw, st, sphi, npw, st, zero, d_u_, M, mm, nk);
  heev_batched(dev_, d_u_, M, d_lam_, nk, real);
  {
    std::vector<double> lam(static_cast<std::size_t>(nk) * M);
    dev_.download(lam.data(), d_lam_, lam.size() * sizeof(double));
    const double lmin = *std::min_element(lam.begin(), lam.end());
    LDFT_REQUIRE(lmin > 1e-8, "ortho-atomic Hubbard projectors: the overlap of the atomic wavefunctions is "
                              "singular (smallest eigenvalue " << lmin << ")");
  }
  // X = U diag(lam^{-1/2}) U^H, then E^T X (kept) and X E
  c64* v = ar.alloc<c64>(nk * mm);
  c64* x = ar.alloc<c64>(nk * mm);
  c64* xc = ar.alloc<c64>(nk * shm);
  const c64* u = d_u_;
  const double* lam = d_lam_;
  const i32* hub_col = d_hub_col_;
  c64* xr = d_xr_;
  parallel_for(dev_, nk * mm, [=] __device__(i64 i) {
    const i64 k = i / mm;
    const int col = static_cast<int>((i % mm) / M);
    v[i] = u[i] * (1.0 / sqrt(lam[k * M + col]));
  });
  gemm_batched(dev_, 'N', 'C', M, M, M, one, v, M, mm, u, M, mm, zero, x, M, mm, nk);
  parallel_for(dev_, nk * shm, [=] __device__(i64 i) {
    const i64 k = i / shm, r = i % shm;
    // xr (nh x M): element (h, j) = X[hub(h), j]; xc (M x nh): element (j, h) = X[j, hub(h)]
    const int h = static_cast<int>(r % nh), j = static_cast<int>(r / nh);
    xr[i] = x[k * mm + hub_col[h] + static_cast<i64>(M) * j];
    const int j2 = static_cast<int>(r % M), h2 = static_cast<int>(r / M);
    xc[i] = x[k * mm + j2 + static_cast<i64>(M) * hub_col[h2]];
  });
  // T = S Phi X E
  c64* t = ar.alloc<c64>(static_cast<i64>(nk) * nh * npw);
  wave_gemm(dev_, real, 'N', 'N', npw, nh, M, one, sphi, npw, st, xc, M, shm, zero, t, npw, hub.table_stride(), nk);
  hub.assign_table(t);
}

void OrthoAtomic::adjoints(const c64* y_t, int nspin, c64* y_phi, c64* y_beta) const {
  ScopedTimer timer(dev_, "ortho-atomic adjoints");
  const int nk = basis_.nk(), npw = basis_.npw_pad(), M = m_, nh = nh_;
  const bool real = basis_.gamma_half();
  const i64 st = static_cast<i64>(M) * npw, sth = static_cast<i64>(nh) * npw, mm = static_cast<i64>(M) * M,
            shm = static_cast<i64>(nh) * M;
  const c64 one{1.0, 0.0}, zero{0.0, 0.0};
  const c64* phi = all_.d_table();
  const c64* sphi = beta_ ? d_sphi_ : phi;
  const c64* u = d_u_;
  const double* lam = d_lam_;
  const i32* hub_col = d_hub_col_;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  c64* wa = ar.alloc<c64>(nk * shm);
  c64* w = ar.alloc<c64>(nk * mm);
  c64* t1 = ar.alloc<c64>(nk * mm);
  c64* z = ar.alloc<c64>(nk * mm);
  c64* zh = ar.alloc<c64>(nk * mm);
  c64* l = ar.alloc<c64>(nk * st);
  const int nb = beta_ ? beta_->nproj() : 0;
  const i64 sbm = static_cast<i64>(nb) * M, stb = static_cast<i64>(nb) * npw;
  c64 *bl = nullptr, *c2 = nullptr, *c1h = nullptr, *c2h = nullptr;
  if (beta_) {
    bl = ar.alloc<c64>(nk * sbm);
    c2 = ar.alloc<c64>(nk * sbm);
    c1h = ar.alloc<c64>(nk * sbm);
    c2h = ar.alloc<c64>(nk * sbm);
    // C1^H (M x nb), the same for both spins
    const c64* c1 = d_c1_;
    parallel_for(dev_, nk * sbm, [=] __device__(i64 i) {
      const i64 k = i / sbm, r = i % sbm;
      const int j = static_cast<int>(r % M), b = static_cast<int>(r / M);
      c1h[i] = conj(c1[k * sbm + b + static_cast<i64>(nb) * j]);
    });
  }
  for (int s = 0; s < nspin; ++s) {
    const c64* y = y_t + s * nk * sth;
    c64* yp = y_phi + s * nk * st;
    // W = (S Phi)^H y E^T: the columns of the Hubbard projectors
    wave_gemm(dev_, real, 'C', 'N', M, nh, npw, one, sphi, npw, st, y, npw, sth, zero, wa, M, shm, nk);
    dev_.zero(w, static_cast<std::size_t>(nk) * mm * sizeof(c64));
    parallel_for(dev_, nk * shm, [=] __device__(i64 i) {
      const i64 k = i / shm, r = i % shm;
      const int j = static_cast<int>(r % M), h = static_cast<int>(r / M);
      w[k * mm + j + static_cast<i64>(M) * hub_col[h]] = wa[i];
    });
    // F o (U^H W U)
    gemm_batched(dev_, 'C', 'N', M, M, M, one, u, M, mm, w, M, mm, zero, t1, M, mm, nk);
    gemm_batched(dev_, 'N', 'N', M, M, M, one, t1, M, mm, u, M, mm, zero, w, M, mm, nk);
    parallel_for(dev_, nk * mm, [=] __device__(i64 i) {
      const i64 k = i / mm, r = i % mm;
      const double si = sqrt(lam[k * M + r % M]), sj = sqrt(lam[k * M + r / M]);
      w[i] = w[i] * (-1.0 / (si * sj * (si + sj)));
    });
    // Z = U (...) U^H and Z^H
    gemm_batched(dev_, 'N', 'N', M, M, M, one, u, M, mm, w, M, mm, zero, t1, M, mm, nk);
    gemm_batched(dev_, 'N', 'C', M, M, M, one, t1, M, mm, u, M, mm, zero, z, M, mm, nk);
    parallel_for(dev_, nk * mm, [=] __device__(i64 i) {
      const i64 k = i / mm, r = i % mm;
      const i64 a = r % M, b = r / M;
      zh[i] = conj(z[k * mm + b + M * a]);
    });
    // L = y (E^T X) + Phi Z
    wave_gemm(dev_, real, 'N', 'N', npw, M, nh, one, y, npw, sth, d_xr_, nh, shm, zero, l, npw, st, nk);
    wave_gemm(dev_, real, 'N', 'N', npw, M, M, one, phi, npw, st, z, M, mm, one, l, npw, st, nk);
    // y_Phi = L + S Phi Z^H (+ B q B^H L below)
    dev_.copy(yp, l, static_cast<std::size_t>(nk) * st * sizeof(c64));
    wave_gemm(dev_, real, 'N', 'N', npw, M, M, one, sphi, npw, st, zh, M, mm, one, yp, npw, st, nk);
    if (beta_) {
      // C2 = q B^H L; y_Phi += B C2; y_B = L C1^H + Phi C2^H
      wave_gemm(dev_, real, 'C', 'N', nb, M, npw, one, beta_->d_table(), npw, beta_->table_stride(), l, npw, st, zero, bl,
                nb, sbm, nk);
      beta_->apply_q(bl, c2, static_cast<i64>(nk) * M, M);
      wave_gemm(dev_, real, 'N', 'N', npw, M, nb, one, beta_->d_table(), npw, beta_->table_stride(), c2, nb, sbm, one, yp,
                npw, st, nk);
      parallel_for(dev_, nk * sbm, [=] __device__(i64 i) {
        const i64 k = i / sbm, r = i % sbm;
        const int j = static_cast<int>(r % M), b = static_cast<int>(r / M);
        c2h[i] = conj(c2[k * sbm + b + static_cast<i64>(nb) * j]);
      });
      c64* yb = y_beta + s * nk * stb;
      wave_gemm(dev_, real, 'N', 'N', npw, nb, M, one, l, npw, st, c1h, M, sbm, zero, yb, npw, stb, nk);
      wave_gemm(dev_, real, 'N', 'N', npw, nb, M, one, phi, npw, st, c2h, M, sbm, one, yb, npw, stb, nk);
    }
  }
}

}  // namespace ldft
