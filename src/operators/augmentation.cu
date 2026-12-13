#include "operators/augmentation.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include "core/parallel_for.cuh"
#include "crystal/form_factors.hpp"
#include "numerics/blas.hpp"
#include "numerics/gaunt.hpp"
#include "numerics/special.hpp"

namespace ldft {
namespace {

inline constexpr int kMaxRadial = 96;  // augmentation functions of one species

// index of the pair (i <= j) of n projector functions
LDFT_HD inline int pair_index(int i, int j, int n) { return i * n - i * (i - 1) / 2 + (j - i); }

struct QPointers {
  const c64* q[kMaxSpecies];
};

}  // namespace

Augmentation::Augmentation(Device& dev, RhoGrid& grid, const SpeciesTables& tables,
                           const std::vector<Species>& species, const AtomList& atoms, const NonlocalProjectors& nl,
                           int nspin)
    : dev_(dev), grid_(grid), atoms_(atoms), nl_(nl), nspin_(nspin), natoms_(atoms.natoms()), nmax_(nl.nmax()) {
  const int nsp = static_cast<int>(species.size());
  const int ng = grid.ng();
  const double vol = grid.basis().lattice().volume();
  Arena& ar = dev.arena();
  const Gaunt gaunt(kLMax);

  // the half sphere (class comment): G with a sphere index not above that of -G
  {
    const auto dims = grid.basis().fft_dims();
    const int nx = dims[0], ny = dims[1], nz = dims[2];
    const auto& idx = grid.basis().rho_sphere().fft_index;
    std::vector<i32> where(static_cast<std::size_t>(nx) * ny * nz, -1), half, neg;
    std::vector<double> w;
    for (int g = 0; g < ng; ++g) where[idx[g]] = g;
    for (int g = 0; g < ng; ++g) {
      const int x = idx[g] / (ny * nz), y = (idx[g] / nz) % ny, z = idx[g] % nz;
      const int xn = x ? nx - x : 0, yn = y ? ny - y : 0, zn = z ? nz - z : 0;
      const int p = where[(static_cast<std::size_t>(xn) * ny + yn) * nz + zn];
      LDFT_REQUIRE(p >= 0, "augmentation: the density sphere holds a vector without its negative");
      if (g > p) continue;
      half.push_back(g);
      neg.push_back(p);
      w.push_back(g == p ? 1.0 : 2.0);
    }
    nhalf_ = static_cast<int>(half.size());
    d_half_ = ar.alloc<i32>(nhalf_);
    d_half_neg_ = ar.alloc<i32>(nhalf_);
    d_half_w_ = ar.alloc<double>(nhalf_);
    dev.upload(d_half_, half.data(), half.size() * sizeof(i32));
    dev.upload(d_half_neg_, neg.data(), neg.size() * sizeof(i32));
    dev.upload(d_half_w_, w.data(), w.size() * sizeof(double));
  }

  // per species: the projector functions (beta, l, m) in the order of NonlocalProjectors
  std::vector<std::vector<std::array<int, 3>>> funcs(nsp);
  for (int s = 0; s < nsp; ++s) {
    for (int b = 0; b < species[s].nbeta(); ++b)
      for (int m = -species[s].betas[b].l; m <= species[s].betas[b].l; ++m)
        funcs[s].push_back({b, species[s].betas[b].l, m});
    nh_.push_back(static_cast<int>(funcs[s].size()));
    LDFT_REQUIRE(nh_[s] <= nmax_ || atoms.count(s) == 0, "augmentation: projector count mismatch");
  }
  d_species_nh_ = ar.alloc<i32>(nsp);
  dev.upload(d_species_nh_, nh_.data(), nsp * sizeof(i32));
  d_atom_species_ = ar.alloc<i32>(natoms_);
  dev.upload(d_atom_species_, atoms.species().data(), natoms_ * sizeof(i32));

  qmat_.assign(block(), 0.0);
  d0_.assign(block(), 0.0);
  std::vector<std::vector<double>> q_species(nsp), d_species(nsp);
  for (int s = 0; s < nsp; ++s) {
    const Species& sp = species[s];
    const int nh = nh_[s];
    q_species[s].assign(static_cast<std::size_t>(nh) * nh, 0.0);
    d_species[s].assign(static_cast<std::size_t>(nh) * nh, 0.0);
    for (int i = 0; i < nh; ++i)
      for (int j = 0; j < nh; ++j)
        if (funcs[s][i][1] == funcs[s][j][1] && funcs[s][i][2] == funcs[s][j][2])
          d_species[s][i * nh + j] = sp.dij[funcs[s][i][0] * sp.nbeta() + funcs[s][j][0]];
    if (!sp.ultrasoft || sp.qfunc.empty()) continue;
    LDFT_REQUIRE(static_cast<int>(sp.qfunc.size()) <= kMaxRadial, "too many augmentation functions in " << sp.path);
    const int npair = nh * (nh + 1) / 2;
    npair_max_ = std::max(npair_max_, npair);
    // the terms of Q_ij(G): pair, LM, radial function, Gaunt coefficient
    std::vector<i32> t_pair, t_lm, t_rad, t_L;
    std::vector<double> t_coef;
    for (int i = 0; i < nh; ++i)
      for (int j = i; j < nh; ++j) {
        const int bi = funcs[s][i][0], bj = funcs[s][j][0];
        const int lmi = lm_index(funcs[s][i][1], funcs[s][i][2]), lmj = lm_index(funcs[s][j][1], funcs[s][j][2]);
        for (int c = 0; c < static_cast<int>(sp.qfunc.size()); ++c) {
          const AugmentationFunction& f = sp.qfunc[c];
          if (f.ib != std::min(bi, bj) || f.jb != std::max(bi, bj)) continue;
          for (int M = -f.L; M <= f.L; ++M) {
            const double g = gaunt(lm_index(f.L, M), lmi, lmj);
            if (std::fabs(g) < 1e-14) continue;
            t_pair.push_back(pair_index(i, j, nh));
            t_lm.push_back(lm_index(f.L, M));
            t_rad.push_back(c);
            t_L.push_back(f.L);
            t_coef.push_back(g);
          }
          // q_ij = int Q_ij: the L = 0 function at q = 0 (4 pi Y_00 c(00; lm, lm) = 1)
          if (f.L == 0 && lmi == lmj) {
            const double q = FormFactors::qaug_at(sp, c, 0.0);
            q_species[s][i * nh + j] = q_species[s][j * nh + i] = q;
          }
        }
      }
    const int nterm = static_cast<int>(t_pair.size());
    c64* qg = ar.alloc_zero<c64>(static_cast<i64>(npair) * nhalf_);
    d_qg_[s] = qg;
    if (nterm == 0) continue;
    LDFT_REQUIRE(2 * sp.lmax <= kLMaxAug, "augmentation charges up to L = " << kLMaxAug << " are supported");
    fill_q(qg, t_pair, t_lm, t_rad, t_L, t_coef, tables.d_qaug() + tables.qaug_offset(s),
           static_cast<int>(sp.qfunc.size()), 2 * sp.lmax);
    auto keep = [&](const std::vector<i32>& v) {
      i32* d = ar.alloc<i32>(v.size());
      dev.upload(d, v.data(), v.size() * sizeof(i32));
      return d;
    };
    double* d_coef = ar.alloc<double>(nterm);
    dev.upload(d_coef, t_coef.data(), nterm * sizeof(double));
    terms_[s] = Terms{keep(t_pair), keep(t_lm), keep(t_rad), keep(t_L), d_coef, tables.d_qaug() + tables.qaug_offset(s),
                      nterm, static_cast<int>(sp.qfunc.size()), 2 * sp.lmax};
  }
  for (int a = 0; a < natoms_; ++a) {
    const int s = atoms.species()[a], nh = nh_[s];
    for (int i = 0; i < nh; ++i)
      for (int j = 0; j < nh; ++j) {
        const std::size_t o = (static_cast<std::size_t>(a) * nmax_ + i) * nmax_ + j;
        qmat_[o] = q_species[s][i * nh + j];
        d0_[o] = d_species[s][i * nh + j];
      }
  }
}

void Augmentation::fill_q(c64* qg, const std::vector<i32>& t_pair, const std::vector<i32>& t_lm,
                          const std::vector<i32>& t_rad, const std::vector<i32>& t_L,
                          const std::vector<double>& t_coef, const BetaView* views, int nrad, int lmax_aug) {
  Arena& ar = dev_.arena();
  ArenaScope scope(ar);
  const int nterm = static_cast<int>(t_pair.size()), nhalf = nhalf_;
  const i32* half = d_half_;
  auto put = [&](const std::vector<i32>& v) {
    i32* d = ar.alloc<i32>(v.size());
    dev_.upload(d, v.data(), v.size() * sizeof(i32));
    return d;
  };
  const i32* dp = put(t_pair);
  const i32* dlm = put(t_lm);
  const i32* drad = put(t_rad);
  const i32* dl = put(t_L);
  double* dc = ar.alloc<double>(nterm);
  dev_.upload(dc, t_coef.data(), nterm * sizeof(double));
  const double* gv = grid_.basis().d_rho_g();
  const double pref = 4.0 * 3.14159265358979323846 / grid_.basis().lattice().volume();
  parallel_for(dev_, nhalf, [=] __device__(i64 k) {
    const i64 g = half[k];
    const double x = gv[3 * g], y = gv[3 * g + 1], z = gv[3 * g + 2];
    const double q = sqrt(x * x + y * y + z * z);
    double ylm[(kLMaxAug + 1) * (kLMaxAug + 1)];
    real_ylm(lmax_aug, x, y, z, ylm);
    double rad[kMaxRadial];
    for (int c = 0; c < nrad; ++c) rad[c] = table_eval(views[c].table, q);
    for (int t = 0; t < nterm; ++t) {
      const double v = pref * dc[t] * rad[drad[t]] * ylm[dlm[t]];
      // (-i)^L
      c64 add;
      switch (dl[t] & 3) {
        case 0: add = c64{v, 0.0}; break;
        case 1: add = c64{0.0, -v}; break;
        case 2: add = c64{-v, 0.0}; break;
        default: add = c64{0.0, v}; break;
      }
      qg[static_cast<i64>(dp[t]) * nhalf + k] += add;
    }
  });
  dev_.sync();
}

template <class R>
void Augmentation::becsum(const Cplx<R>* psi, const double* weight, int nband, std::vector<double>& bec) const {
  ScopedTimer timer(dev_, "augmentation: becsum");
  // the projections in the wavefunctions' basis: with real wavefunctions at Gamma the half sphere, whose
  // real products give <beta|psi> with zero imaginary parts
  const PwBasis& basis = nl_.basis();
  const bool real = basis.gamma_half();
  const int nk = basis.nk(), nproj = nl_.nproj(), nm = nmax_, natoms = natoms_;
  const int npw = basis.npw_pad();
  const i64 per_spin = static_cast<i64>(nk) * nband, nvec = nspin_ * per_spin;
  const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
  bec.assign(static_cast<std::size_t>(nspin_) * block(), 0.0);
  if (nproj == 0) return;
  ArenaScope scope(dev_.arena());
  Cplx<R>* p = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  const Cplx<R>* table = nl_.table<R>();
  LDFT_REQUIRE(table != nullptr, "projectors were not built in this precision");
  for (int s = 0; s < nspin_; ++s)
    wave_gemm(dev_, real, 'C', 'N', nproj, nband, npw, Cplx<R>{1, 0}, table, npw, nl_.table_stride(), psi + s * nk * sx,
              npw, sx, Cplx<R>{0, 0}, p + s * nk * sp, nproj, sp, nk);
  const i64 rows = static_cast<i64>(bec.size());
  double* d_bec = dev_.arena().alloc<double>(rows);
  const i32* a_off = nl_.d_atom_offset();
  const i32* a_n = nl_.d_atom_count();
  reduce_rows(dev_, rows, per_spin, [=] __device__(i64 row, i64 c) {
    const int j = static_cast<int>(row % nm), i = static_cast<int>((row / nm) % nm);
    const int a = static_cast<int>((row / (nm * nm)) % natoms);
    const i64 spin = row / (static_cast<i64>(nm) * nm * natoms);
    if (i >= a_n[a] || j >= a_n[a]) return 0.0;
    const i64 w = spin * per_spin + c;
    const Cplx<R> pi = p[w * nproj + a_off[a] + i], pj = p[w * nproj + a_off[a] + j];
    return weight[w] * (static_cast<double>(pi.re) * pj.re + static_cast<double>(pi.im) * pj.im);
  }, d_bec);
  dev_.download(bec.data(), d_bec, bec.size() * sizeof(double));
  for (std::size_t blk = 0; blk < bec.size() / (nm * nm); ++blk) {
    double* b = bec.data() + blk * nm * nm;
    for (int i = 0; i < nm; ++i)
      for (int j = i; j < nm; ++j) b[i * nm + j] = b[j * nm + i] = 0.5 * (b[i * nm + j] + b[j * nm + i]);
  }
}

void Augmentation::add_density(const std::vector<double>& bec, double* rho) {
  if (npair_max_ == 0) return;
  ScopedTimer timer(dev_, "augmentation: density");
  LDFT_REQUIRE(bec.size() == static_cast<std::size_t>(nspin_) * block(), "becsum has the wrong size");
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), natoms = natoms_, npm = npair_max_, nm = nmax_;
  ArenaScope scope(dev_.arena());
  // packed pairs, off-diagonal ones counted twice
  std::vector<double> packed(static_cast<std::size_t>(natoms) * npm, 0.0);
  double* d_pack = dev_.arena().alloc<double>(packed.size());
  c64* aug = dev_.arena().alloc<c64>(ng);
  double* r = dev_.arena().alloc<double>(n);
  QPointers qp;
  for (int s = 0; s < kMaxSpecies; ++s) qp.q[s] = d_qg_[s];
  const i32* a_spec = d_atom_species_;
  const i32* s_nh = d_species_nh_;
  const double* cart = atoms_.d_cart();
  const double* gv = grid_.basis().d_rho_g();
  const int nhalf = nhalf_;
  const i32 *half = d_half_, *neg = d_half_neg_;
  for (int s = 0; s < nspin_; ++s) {
    for (int a = 0; a < natoms; ++a) {
      const int sp = atoms_.species()[a];
      if (!d_qg_[sp]) continue;
      const int nh = nh_[sp];
      for (int i = 0; i < nh; ++i)
        for (int j = i; j < nh; ++j)
          packed[static_cast<std::size_t>(a) * npm + pair_index(i, j, nh)] =
              (i == j ? 1.0 : 2.0) * bec[((static_cast<std::size_t>(s) * natoms + a) * nm + i) * nm + j];
    }
    dev_.upload(d_pack, packed.data(), packed.size() * sizeof(double));
    // on the half sphere; the charge is real, so its coefficient at -G is the conjugate
    parallel_for(dev_, nhalf, [=] __device__(i64 k) {
      const i64 g = half[k];
      c64 acc{0.0, 0.0};
      for (int a = 0; a < natoms; ++a) {
        const int sp = a_spec[a];
        const c64* q = qp.q[sp];
        if (!q) continue;
        const int nh = s_nh[sp], npair = nh * (nh + 1) / 2;
        c64 sum{0.0, 0.0};
        for (int pr = 0; pr < npair; ++pr) sum += q[static_cast<i64>(pr) * nhalf + k] * d_pack[a * npm + pr];
        const double ph = -(gv[3 * g] * cart[3 * a] + gv[3 * g + 1] * cart[3 * a + 1] + gv[3 * g + 2] * cart[3 * a + 2]);
        double sn, cs;
        sincos(ph, &sn, &cs);
        acc += sum * c64{cs, sn};
      }
      const i64 gn = neg[k];
      if (gn == g) {
        aug[g] = c64{acc.re, 0.0};
      } else {
        aug[g] = acc;
        aug[gn] = c64{acc.re, -acc.im};
      }
    });
    grid_.g_to_r(aug, r);
    double* rho_s = rho + s * n;
    parallel_for(dev_, n, [=] __device__(i64 i) { rho_s[i] += r[i]; });
  }
  dev_.sync();
}

void Augmentation::screened_d(const double* veff, std::vector<double>& dmat) {
  ScopedTimer timer(dev_, "augmentation: screened D");
  const int natoms = natoms_, npm = npair_max_, nm = nmax_;
  dmat.assign(static_cast<std::size_t>(nspin_) * block(), 0.0);
  for (int s = 0; s < nspin_; ++s) std::copy(d0_.begin(), d0_.end(), dmat.begin() + s * block());
  if (npm == 0) return;
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nsp = static_cast<int>(nh_.size());
  const double vol = grid_.basis().lattice().volume();
  Arena& ar = dev_.arena();
  ArenaScope scope(ar);
  c64* vg = ar.alloc<c64>(ng);
  // Omega sum_G Re[ conj(V(G)) exp(-i G.R_a) Q_ij(G) ] = Omega sum_half w Re[Q W], W[G][atom] = conj(V(G))
  // exp(-i G.R_a): per species a real matrix product of the tables, read as 2 nhalf reals (re, im) per pair,
  // with w conj(W) read alike. The contraction (some 2e5 reals against outputs of pairs x atoms) is split
  // into kSplit-real slices, a batched product, summed in a fixed order afterwards. The atoms in chunks whose
  // W fits in half of the free arena (at most 256 MiB). (Until 29 Nov 2026, morning, one reduction per atom
  // and pair with a sine and cosine per G, 77 ms a step for Si64 PAW at Gamma; then a complex product over
  // the whole sphere, 24 ms.)
  constexpr int kSplit = 8192;
  const int nhalf = nhalf_;
  const i64 kr = 2 * static_cast<i64>(nhalf);
  const int nslice = static_cast<int>((kr + kSplit - 1) / kSplit), nfull = static_cast<int>(kr / kSplit);
  const std::size_t free_bytes = ar.capacity() - ar.used();
  const std::size_t per_atom =
      static_cast<std::size_t>(nhalf) * sizeof(c64) + static_cast<std::size_t>(nslice + 1) * npm * sizeof(double) + 64;
  const int chunk = static_cast<int>(std::clamp<std::size_t>(std::min<std::size_t>(free_bytes / 2, 256u << 20) / per_atom,
                                                             1, static_cast<std::size_t>(natoms)));
  c64* wph = ar.alloc<c64>(static_cast<i64>(chunk) * nhalf);
  double* d_part = ar.alloc<double>(static_cast<i64>(nslice) * npm * chunk);
  double* d_c = ar.alloc<double>(static_cast<i64>(npm) * chunk);
  i32* d_idx = ar.alloc<i32>(chunk);
  std::vector<double> c(static_cast<std::size_t>(npm) * chunk);
  const double* cart = atoms_.d_cart();
  const double* gv = grid_.basis().d_rho_g();
  const i32* half = d_half_;
  const double* hw = d_half_w_;
  std::vector<std::vector<i32>> members(nsp);
  for (int a = 0; a < natoms; ++a) members[atoms_.species()[a]].push_back(a);
  for (int s = 0; s < nspin_; ++s) {
    grid_.r_to_g(veff + s * n, vg);
    const c64* v = vg;
    for (int sp = 0; sp < nsp; ++sp) {
      const c64* q = d_qg_[sp];
      if (!q || members[sp].empty()) continue;
      const int nh = nh_[sp], npair = nh * (nh + 1) / 2;
      const std::vector<i32>& list = members[sp];
      for (std::size_t first = 0; first < list.size(); first += chunk) {
        const int na = static_cast<int>(std::min<std::size_t>(chunk, list.size() - first));
        dev_.upload(d_idx, list.data() + first, na * sizeof(i32));
        const i32* idx = d_idx;
        c64* w = wph;
        parallel_for(dev_, static_cast<i64>(na) * nhalf, [=] __device__(i64 i) {
          const int a = idx[i / nhalf];
          const i64 k = i % nhalf, g = half[k];
          const double ph = -(gv[3 * g] * cart[3 * a] + gv[3 * g + 1] * cart[3 * a + 1] + gv[3 * g + 2] * cart[3 * a + 2]);
          double sn, cs;
          sincos(ph, &sn, &cs);
          const c64 vv = v[g];  // W = conj(V) (cs + i sn); stored: w conj(W), so that Q.re W.re - Q.im W.im is a dot
          const double wk = hw[k];
          w[i] = c64{wk * (vv.re * cs + vv.im * sn), -wk * (vv.re * sn - vv.im * cs)};
        });
        const double* qr = reinterpret_cast<const double*>(q);
        const double* wr = reinterpret_cast<const double*>(wph);
        const i64 sc = static_cast<i64>(npair) * na;
        if (nfull > 0)
          gemm_batched(dev_, 'T', 'N', npair, na, kSplit, 1.0, qr, static_cast<int>(kr), kSplit, wr, static_cast<int>(kr),
                       kSplit, 0.0, d_part, npair, sc, nfull);
        if (nslice > nfull)
          gemm_batched(dev_, 'T', 'N', npair, na, static_cast<int>(kr - static_cast<i64>(nfull) * kSplit), 1.0,
                       qr + static_cast<i64>(nfull) * kSplit, static_cast<int>(kr), 0, wr + static_cast<i64>(nfull) * kSplit,
                       static_cast<int>(kr), 0, 0.0, d_part + nfull * sc, npair, 0, 1);
        const double* part = d_part;
        double* cc = d_c;
        const int ns_ = nslice;
        parallel_for(dev_, sc, [=] __device__(i64 e) {
          double t = 0.0;
          for (int p = 0; p < ns_; ++p) t += part[p * sc + e];
          cc[e] = t;
        });
        dev_.download(c.data(), d_c, static_cast<std::size_t>(sc) * sizeof(double));
        for (int j = 0; j < na; ++j) {
          const int a = list[first + j];
          for (int i1 = 0; i1 < nh; ++i1)
            for (int i2 = i1; i2 < nh; ++i2) {
              const double val = vol * c[static_cast<std::size_t>(j) * npair + pair_index(i1, i2, nh)];
              dmat[((static_cast<std::size_t>(s) * natoms + a) * nm + i1) * nm + i2] += val;
              if (i2 != i1) dmat[((static_cast<std::size_t>(s) * natoms + a) * nm + i2) * nm + i1] += val;
            }
        }
      }
    }
  }
}

void Augmentation::add_forces(const double* veff, const std::vector<double>& bec, std::vector<Vec3>& f) {
  if (npair_max_ == 0) return;
  ScopedTimer timer(dev_, "augmentation: forces");
  LDFT_REQUIRE(bec.size() == static_cast<std::size_t>(nspin_) * block(), "becsum has the wrong size");
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), natoms = natoms_, npm = npair_max_, nm = nmax_;
  const double vol = grid_.basis().lattice().volume();
  ArenaScope scope(dev_.arena());
  std::vector<double> packed(static_cast<std::size_t>(natoms) * npm, 0.0), out(static_cast<std::size_t>(natoms) * 3);
  double* d_pack = dev_.arena().alloc<double>(packed.size());
  double* d_out = dev_.arena().alloc<double>(out.size());
  c64* vg = dev_.arena().alloc<c64>(ng);
  QPointers qp;
  for (int s = 0; s < kMaxSpecies; ++s) qp.q[s] = d_qg_[s];
  const i32* a_spec = d_atom_species_;
  const i32* s_nh = d_species_nh_;
  const double* cart = atoms_.d_cart();
  const double* gv = grid_.basis().d_rho_g();
  for (int s = 0; s < nspin_; ++s) {
    for (int a = 0; a < natoms; ++a) {
      const int sp = atoms_.species()[a];
      if (!d_qg_[sp]) continue;
      const int nh = nh_[sp];
      for (int i = 0; i < nh; ++i)
        for (int j = i; j < nh; ++j)
          packed[static_cast<std::size_t>(a) * npm + pair_index(i, j, nh)] =
              (i == j ? 1.0 : 2.0) * bec[((static_cast<std::size_t>(s) * natoms + a) * nm + i) * nm + j];
    }
    dev_.upload(d_pack, packed.data(), packed.size() * sizeof(double));
    grid_.r_to_g(veff + s * n, vg);
    const int nhalf = nhalf_;
    const i32* half = d_half_;
    const double* hw = d_half_w_;
    reduce_rows_k<3>(dev_, natoms, nhalf, [=] __device__(i64 a, i64 k, double* acc) {
      const int sp = a_spec[a];
      const c64* q = qp.q[sp];
      if (!q) return;
      const i64 g = half[k];
      const int nh = s_nh[sp], npair = nh * (nh + 1) / 2;
      c64 sum{0.0, 0.0};
      for (int pr = 0; pr < npair; ++pr) sum += q[static_cast<i64>(pr) * nhalf + k] * d_pack[a * npm + pr];
      const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
      const double ph = -(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2]);
      double sn, cs;
      sincos(ph, &sn, &cs);
      const c64 t = sum * c64{cs, sn};
      // Re[ conj(V) (-i G) t ] = G (V.re t.im - V.im t.re), the same at -G: weight w
      const double w = hw[k] * (vg[g].re * t.im - vg[g].im * t.re);
      acc[0] -= gx * w;
      acc[1] -= gy * w;
      acc[2] -= gz * w;
    }, d_out);
    dev_.download(out.data(), d_out, out.size() * sizeof(double));
    for (int a = 0; a < natoms; ++a)
      for (int c = 0; c < 3; ++c) f[a][c] += vol * out[3 * a + c];
  }
}

void Augmentation::add_stress(const double* veff, const std::vector<double>& bec, Mat3& out) {
  if (npair_max_ == 0) return;
  ScopedTimer timer(dev_, "augmentation: stress");
  LDFT_REQUIRE(bec.size() == static_cast<std::size_t>(nspin_) * block(), "becsum has the wrong size");
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), natoms = natoms_, npm = npair_max_, nm = nmax_, nsp = static_cast<int>(nh_.size());
  const double vol = grid_.basis().lattice().volume();
  Arena& ar = dev_.arena();
  ArenaScope scope(ar);
  c64* vg = ar.alloc<c64>(ng);
  // sum_a Re[ conj(V(G)) exp(-i G.R_a) d(Omega Q_ij(G)) / d eps ] becsum_a,ij: the atoms first, as
  // U[G][pair] = sum_a W[G][a] B[a][pair] (W = conj(V) exp(-i G.R_a), B the packed becsum; a matrix product
  // per species and block of G), then one evaluation of the strained Y_LM and radial tables per G. (Until 29
  // Nov 2026 those were evaluated per atom and G: 0.95 s for Si64 PAW at Gamma.)
  // (over the half sphere, weight 2: the term at -G is the conjugate of that at G)
  constexpr int kBlockG = 16384;
  const int nhalf = nhalf_;
  const i32* half = d_half_;
  const double* hw = d_half_w_;
  const int gb = std::min(nhalf, kBlockG);
  std::vector<std::vector<i32>> members(nsp);
  for (int a = 0; a < natoms; ++a) members[atoms_.species()[a]].push_back(a);
  std::size_t na_max = 1;
  for (const auto& m : members) na_max = std::max(na_max, m.size());
  c64* w = ar.alloc<c64>(static_cast<i64>(gb) * na_max);
  c64* u = ar.alloc<c64>(static_cast<i64>(gb) * npm);
  c64* d_pk = ar.alloc<c64>(static_cast<i64>(na_max) * npm);
  i32* d_idx = ar.alloc<i32>(na_max);
  std::vector<c64> pk(na_max * npm);
  const double* cart = atoms_.d_cart();
  const double* gv = grid_.basis().d_rho_g();
  const double h = 1e-4;
  double total[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int s = 0; s < nspin_; ++s) {
    grid_.r_to_g(veff + s * n, vg);
    const c64* v = vg;
    for (int sp = 0; sp < nsp; ++sp) {
      if (terms_[sp].nterm == 0 || members[sp].empty()) continue;
      const i32 *t_pair = terms_[sp].pair, *t_lm = terms_[sp].lm, *t_rad = terms_[sp].rad, *t_L = terms_[sp].L;
      const double* t_coef = terms_[sp].coef;
      const BetaView* t_views = terms_[sp].views;
      const int nterm = terms_[sp].nterm, nrad = terms_[sp].nrad, lmax = terms_[sp].lmax;
      const std::vector<i32>& list = members[sp];
      const int na = static_cast<int>(list.size()), nh = nh_[sp], npair = nh * (nh + 1) / 2;
      // B [na][npair], column-major (off-diagonal pairs counted twice)
      for (int j = 0; j < na; ++j)
        for (int i1 = 0; i1 < nh; ++i1)
          for (int i2 = i1; i2 < nh; ++i2)
            pk[static_cast<std::size_t>(pair_index(i1, i2, nh)) * na + j] =
                c64{(i1 == i2 ? 1.0 : 2.0) * bec[((static_cast<std::size_t>(s) * natoms + list[j]) * nm + i1) * nm + i2], 0.0};
      dev_.upload(d_pk, pk.data(), static_cast<std::size_t>(na) * npair * sizeof(c64));
      dev_.upload(d_idx, list.data(), na * sizeof(i32));
      const i32* idx = d_idx;
      for (int g0 = 0; g0 < nhalf; g0 += gb) {
        const int nbk = std::min(gb, nhalf - g0);
        c64* wb = w;
        parallel_for(dev_, static_cast<i64>(na) * nbk, [=] __device__(i64 i) {
          const int a = idx[i / nbk];
          const i64 g = half[g0 + i % nbk];
          const double ph = -(gv[3 * g] * cart[3 * a] + gv[3 * g + 1] * cart[3 * a + 1] + gv[3 * g + 2] * cart[3 * a + 2]);
          double sn, cs;
          sincos(ph, &sn, &cs);
          const c64 vv = v[g];  // conj(V) (cs + i sn)
          wb[i] = c64{vv.re * cs + vv.im * sn, vv.re * sn - vv.im * cs};
        });
        gemm_batched(dev_, 'N', 'N', nbk, npair, na, c64{1, 0}, w, nbk, 0, d_pk, na, 0, c64{0, 0}, u, nbk, 0, 1);
        const c64* ub = u;
        const auto sum = reduce_sum<6>(dev_, nbk, [=] __device__(i64 gl, double* acc) {
          const i64 g = half[g0 + gl];
          const double wk = hw[g0 + gl];
          const double gvec[3] = {gv[3 * g], gv[3 * g + 1], gv[3 * g + 2]};
          if (gvec[0] * gvec[0] + gvec[1] * gvec[1] + gvec[2] * gvec[2] < 1e-14) return;  // G = 0 does not move
          const int row[6] = {0, 1, 2, 1, 0, 0}, col[6] = {0, 1, 2, 2, 2, 1};
          for (int c = 0; c < 6; ++c) {
            const int ea = row[c], eb = col[c];
            double d = 0.0;
            for (int side = 0; side < 2; ++side) {
              // G at the strain +h (side 0) or -h (side 1) of the symmetric unit strain (a, b): G -> G - eps G
              const double st = side == 0 ? -h : h;
              double q3[3] = {gvec[0], gvec[1], gvec[2]};
              if (ea == eb) {
                q3[ea] += st * gvec[ea];
              } else {
                q3[ea] += 0.5 * st * gvec[eb];
                q3[eb] += 0.5 * st * gvec[ea];
              }
              const double q = sqrt(q3[0] * q3[0] + q3[1] * q3[1] + q3[2] * q3[2]);
              double ylm[(kLMaxAug + 1) * (kLMaxAug + 1)];
              real_ylm(lmax, q3[0], q3[1], q3[2], ylm);
              double rad[kMaxRadial];
              for (int r = 0; r < nrad; ++r) rad[r] = table_eval(t_views[r].table, q);
              // Re[ (-i)^L U ] times the real factor of each term
              double x = 0.0;
              for (int t = 0; t < nterm; ++t) {
                const double f = t_coef[t] * rad[t_rad[t]] * ylm[t_lm[t]];
                const c64 uu = ub[static_cast<i64>(t_pair[t]) * nbk + gl];
                switch (t_L[t] & 3) {
                  case 0: x += f * uu.re; break;
                  case 1: x += f * uu.im; break;
                  case 2: x -= f * uu.re; break;
                  default: x -= f * uu.im; break;
                }
              }
              d += side == 0 ? x : -x;
            }
            // d(Omega Q) / d eps, Omega Q = 4 pi sum ...
            acc[c] += wk * d * (4.0 * 3.14159265358979323846 / (2.0 * h));
          }
        });
        for (int c = 0; c < 6; ++c) total[c] += sum[c];
      }
    }
  }
  const int row[6] = {0, 1, 2, 1, 0, 0}, col[6] = {0, 1, 2, 2, 2, 1};
  for (int c = 0; c < 6; ++c) {
    out.m[row[c]][col[c]] -= total[c] / vol;
    if (row[c] != col[c]) out.m[col[c]][row[c]] -= total[c] / vol;
  }
}

double Augmentation::charge(const std::vector<double>& bec) const {
  double q = 0.0;
  for (int s = 0; s < nspin_; ++s)
    for (std::size_t i = 0; i < block(); ++i) q += bec[s * block() + i] * qmat_[i];
  return q;
}

template void Augmentation::becsum<double>(const c64*, const double*, int, std::vector<double>&) const;
template void Augmentation::becsum<float>(const c32*, const double*, int, std::vector<double>&) const;

}  // namespace ldft
