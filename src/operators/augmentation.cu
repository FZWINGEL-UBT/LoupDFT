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
    c64* qg = ar.alloc_zero<c64>(static_cast<i64>(npair) * ng);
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
  const int nterm = static_cast<int>(t_pair.size()), ng = grid_.ng();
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
  parallel_for(dev_, ng, [=] __device__(i64 g) {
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
      qg[static_cast<i64>(dp[t]) * ng + g] += add;
    }
  });
  dev_.sync();
}

template <class R>
void Augmentation::becsum(const Cplx<R>* psi, const double* weight, int nband, std::vector<double>& bec) const {
  ScopedTimer timer(dev_, "augmentation: becsum");
  const PwBasis& basis = grid_.basis();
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
    gemm_batched(dev_, 'C', 'N', nproj, nband, npw, Cplx<R>{1, 0}, table, npw, nl_.table_stride(), psi + s * nk * sx,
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
  for (int s = 0; s < nspin_; ++s) {
    for (int a = 0; a < natoms; ++a) {
      const int nh = nh_[atoms_.species()[a]];
      for (int i = 0; i < nh; ++i)
        for (int j = i; j < nh; ++j)
          packed[static_cast<std::size_t>(a) * npm + pair_index(i, j, nh)] =
              (i == j ? 1.0 : 2.0) * bec[((static_cast<std::size_t>(s) * natoms + a) * nm + i) * nm + j];
    }
    dev_.upload(d_pack, packed.data(), packed.size() * sizeof(double));
    parallel_for(dev_, ng, [=] __device__(i64 g) {
      c64 acc{0.0, 0.0};
      for (int a = 0; a < natoms; ++a) {
        const int sp = a_spec[a];
        const c64* q = qp.q[sp];
        if (!q) continue;
        const int nh = s_nh[sp], npair = nh * (nh + 1) / 2;
        c64 sum{0.0, 0.0};
        for (int pr = 0; pr < npair; ++pr) sum += q[static_cast<i64>(pr) * ng + g] * d_pack[a * npm + pr];
        const double ph = -(gv[3 * g] * cart[3 * a] + gv[3 * g + 1] * cart[3 * a + 1] + gv[3 * g + 2] * cart[3 * a + 2]);
        double sn, cs;
        sincos(ph, &sn, &cs);
        acc += sum * c64{cs, sn};
      }
      aug[g] = acc;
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
  const int ng = grid_.ng();
  const double vol = grid_.basis().lattice().volume();
  ArenaScope scope(dev_.arena());
  c64* vg = dev_.arena().alloc<c64>(ng);
  const i64 rows = static_cast<i64>(natoms) * npm;
  double* d_out = dev_.arena().alloc<double>(rows);
  std::vector<double> out(rows);
  QPointers qp;
  for (int s = 0; s < kMaxSpecies; ++s) qp.q[s] = d_qg_[s];
  const i32* a_spec = d_atom_species_;
  const i32* s_nh = d_species_nh_;
  const double* cart = atoms_.d_cart();
  const double* gv = grid_.basis().d_rho_g();
  for (int s = 0; s < nspin_; ++s) {
    grid_.r_to_g(veff + s * n, vg);
    // Omega sum_G Re[ conj(V(G)) Q_ij(G) exp(-i G.R) ]
    reduce_rows(dev_, rows, ng, [=] __device__(i64 row, i64 g) {
      const int a = static_cast<int>(row / npm), pr = static_cast<int>(row % npm);
      const int sp = a_spec[a];
      const c64* q = qp.q[sp];
      const int nh = s_nh[sp];
      if (!q || pr >= nh * (nh + 1) / 2) return 0.0;
      const double ph = -(gv[3 * g] * cart[3 * a] + gv[3 * g + 1] * cart[3 * a + 1] + gv[3 * g + 2] * cart[3 * a + 2]);
      double sn, cs;
      sincos(ph, &sn, &cs);
      const c64 t = q[static_cast<i64>(pr) * ng + g] * c64{cs, sn};
      return vg[g].re * t.re + vg[g].im * t.im;
    }, d_out);
    dev_.download(out.data(), d_out, rows * sizeof(double));
    for (int a = 0; a < natoms; ++a) {
      const int nh = nh_[atoms_.species()[a]];
      for (int i = 0; i < nh; ++i)
        for (int j = i; j < nh; ++j) {
          const double v = vol * out[static_cast<std::size_t>(a) * npm + pair_index(i, j, nh)];
          dmat[((static_cast<std::size_t>(s) * natoms + a) * nm + i) * nm + j] += v;
          if (j != i) dmat[((static_cast<std::size_t>(s) * natoms + a) * nm + j) * nm + i] += v;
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
      const int nh = nh_[atoms_.species()[a]];
      for (int i = 0; i < nh; ++i)
        for (int j = i; j < nh; ++j)
          packed[static_cast<std::size_t>(a) * npm + pair_index(i, j, nh)] =
              (i == j ? 1.0 : 2.0) * bec[((static_cast<std::size_t>(s) * natoms + a) * nm + i) * nm + j];
    }
    dev_.upload(d_pack, packed.data(), packed.size() * sizeof(double));
    grid_.r_to_g(veff + s * n, vg);
    reduce_rows_k<3>(dev_, natoms, ng, [=] __device__(i64 a, i64 g, double* acc) {
      const int sp = a_spec[a];
      const c64* q = qp.q[sp];
      if (!q) return;
      const int nh = s_nh[sp], npair = nh * (nh + 1) / 2;
      c64 sum{0.0, 0.0};
      for (int pr = 0; pr < npair; ++pr) sum += q[static_cast<i64>(pr) * ng + g] * d_pack[a * npm + pr];
      const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
      const double ph = -(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2]);
      double sn, cs;
      sincos(ph, &sn, &cs);
      const c64 t = sum * c64{cs, sn};
      // Re[ conj(V) (-i G) t ] = G (V.re t.im - V.im t.re)
      const double w = vg[g].re * t.im - vg[g].im * t.re;
      acc[0] -= gx * w;
      acc[1] -= gy * w;
      acc[2] -= gz * w;
    }, d_out);
    dev_.download(out.data(), d_out, out.size() * sizeof(double));
    for (int a = 0; a < natoms; ++a)
      for (int c = 0; c < 3; ++c) f[a][c] += vol * out[3 * a + c];
  }
}

namespace {
struct AllTerms {
  const i32 *pair[kMaxSpecies], *lm[kMaxSpecies], *rad[kMaxSpecies], *L[kMaxSpecies];
  const double* coef[kMaxSpecies];
  const BetaView* views[kMaxSpecies];
  int nterm[kMaxSpecies], nrad[kMaxSpecies], lmax[kMaxSpecies];
};
}  // namespace

void Augmentation::add_stress(const double* veff, const std::vector<double>& bec, Mat3& out) {
  if (npair_max_ == 0) return;
  ScopedTimer timer(dev_, "augmentation: stress");
  LDFT_REQUIRE(bec.size() == static_cast<std::size_t>(nspin_) * block(), "becsum has the wrong size");
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), natoms = natoms_, npm = npair_max_, nm = nmax_;
  const double vol = grid_.basis().lattice().volume();
  ArenaScope scope(dev_.arena());
  std::vector<double> packed(static_cast<std::size_t>(natoms) * npm, 0.0);
  double* d_pack = dev_.arena().alloc<double>(packed.size());
  c64* vg = dev_.arena().alloc<c64>(ng);
  AllTerms tp;
  for (int s = 0; s < kMaxSpecies; ++s) {
    tp.pair[s] = terms_[s].pair;
    tp.lm[s] = terms_[s].lm;
    tp.rad[s] = terms_[s].rad;
    tp.L[s] = terms_[s].L;
    tp.coef[s] = terms_[s].coef;
    tp.views[s] = terms_[s].views;
    tp.nterm[s] = terms_[s].nterm;
    tp.nrad[s] = terms_[s].nrad;
    tp.lmax[s] = terms_[s].lmax;
  }
  const i32* a_spec = d_atom_species_;
  const double* cart = atoms_.d_cart();
  const double* gv = grid_.basis().d_rho_g();
  const double h = 1e-4;
  double total[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int s = 0; s < nspin_; ++s) {
    for (int a = 0; a < natoms; ++a) {
      const int nh = nh_[atoms_.species()[a]];
      for (int i = 0; i < nh; ++i)
        for (int j = i; j < nh; ++j)
          packed[static_cast<std::size_t>(a) * npm + pair_index(i, j, nh)] =
              (i == j ? 1.0 : 2.0) * bec[((static_cast<std::size_t>(s) * natoms + a) * nm + i) * nm + j];
    }
    dev_.upload(d_pack, packed.data(), packed.size() * sizeof(double));
    grid_.r_to_g(veff + s * n, vg);
    const auto sum = reduce_sum<6>(dev_, static_cast<i64>(natoms) * ng, [=] __device__(i64 idx, double* acc) {
      const int a = static_cast<int>(idx / ng);
      const i64 g = idx % ng;
      const int sp = a_spec[a], nterm = tp.nterm[sp];
      if (nterm == 0) return;
      const double gvec[3] = {gv[3 * g], gv[3 * g + 1], gv[3 * g + 2]};
      if (gvec[0] * gvec[0] + gvec[1] * gvec[1] + gvec[2] * gvec[2] < 1e-14) return;  // G = 0 does not move
      const double ph = -(gvec[0] * cart[3 * a] + gvec[1] * cart[3 * a + 1] + gvec[2] * cart[3 * a + 2]);
      double sn, cs;
      sincos(ph, &sn, &cs);
      // conj(V(G)) exp(-i G.R)
      const c64 w = c64{vg[g].re, -vg[g].im} * c64{cs, sn};
      const int row[6] = {0, 1, 2, 1, 0, 0}, col[6] = {0, 1, 2, 2, 2, 1};
      for (int c = 0; c < 6; ++c) {
        const int ea = row[c], eb = col[c];
        c64 d{0.0, 0.0};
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
          real_ylm(tp.lmax[sp], q3[0], q3[1], q3[2], ylm);
          double rad[kMaxRadial];
          for (int r = 0; r < tp.nrad[sp]; ++r) rad[r] = table_eval(tp.views[sp][r].table, q);
          c64 x{0.0, 0.0};
          for (int t = 0; t < nterm; ++t) {
            const double v = tp.coef[sp][t] * rad[tp.rad[sp][t]] * ylm[tp.lm[sp][t]] * d_pack[a * npm + tp.pair[sp][t]];
            switch (tp.L[sp][t] & 3) {  // (-i)^L
              case 0: x.re += v; break;
              case 1: x.im -= v; break;
              case 2: x.re -= v; break;
              default: x.im += v; break;
            }
          }
          d = side == 0 ? d + x : d - x;
        }
        // Re[ conj(V) exp(-i G.R) d(Omega Q) / d eps ], Omega Q = 4 pi sum ...
        acc[c] += (w.re * d.re - w.im * d.im) * (4.0 * 3.14159265358979323846 / (2.0 * h));
      }
    });
    for (int c = 0; c < 6; ++c) total[c] += sum[c];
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
