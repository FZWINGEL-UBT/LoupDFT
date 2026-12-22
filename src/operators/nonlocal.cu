#include "operators/nonlocal.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/special.hpp"

namespace ldft {
namespace {

int plan_tiles(const std::vector<int>& counts, int limit, std::vector<NonlocalProjectors::Tile>* tiles) {
  LDFT_REQUIRE(limit >= 0, "projector_tile must be nonnegative");
  int first = 0, count = 0, capacity = 0;
  auto finish = [&] {
    if (tiles && count) tiles->push_back({first, count});
    capacity = std::max(capacity, count);
    first += count;
    count = 0;
  };
  for (int n : counts) {
    LDFT_REQUIRE(!limit || n <= limit, "projector_tile=" << limit << " cannot hold an atom with " << n << " projectors");
    if (limit && n > limit - count) finish();
    count += n;
  }
  finish();
  return capacity;
}

}  // namespace

int NonlocalProjectors::tile_capacity(const std::vector<int>& atom_counts, int projector_tile) {
  return plan_tiles(atom_counts, projector_tile, nullptr);
}

NonlocalProjectors::NonlocalProjectors(Device& dev, const PwBasis& basis, const SpeciesTables& tables,
                                       const std::vector<Species>& species, const AtomList& atoms, bool with_single,
                                       int nspin_d, int projector_tile)
    : dev_(dev), basis_(basis), views_(tables.d_betas()), npw_pad_(basis.npw_pad()), natoms_(atoms.natoms()),
      nspin_d_(nspin_d) {
  LDFT_REQUIRE(nspin_d == 1 || nspin_d == 2, "one or two spin blocks of coupling matrices");
  std::vector<std::vector<ProjectorChannel>> channels(species.size());
  int nmax = 0;
  for (int s : atoms.species()) {
    if (!channels[s].empty()) continue;
    LDFT_REQUIRE(!projector_tile || (!species[s].ultrasoft && !species[s].paw),
                 "tiled projectors require norm-conserving pseudopotentials");
    for (int b = 0; b < species[s].nbeta(); ++b)
      channels[s].push_back({tables.beta_offset(s) + b, species[s].betas[b].l});
    nmax = std::max(nmax, species[s].nproj());
  }
  // coupling blocks: D^a_{(b m),(b' m')} = dij[b][b'] if (l, m) = (l', m')
  std::vector<double> dmat(static_cast<std::size_t>(natoms_) * nmax * nmax, 0.0);
  for (int a = 0; a < natoms_; ++a) {
    const Species& sp = species[atoms.species()[a]];
    int i = 0;
    for (int b = 0; b < sp.nbeta(); ++b)
      for (int m = -sp.betas[b].l; m <= sp.betas[b].l; ++m, ++i) {
        int j = 0;
        for (int b2 = 0; b2 < sp.nbeta(); ++b2)
          for (int m2 = -sp.betas[b2].l; m2 <= sp.betas[b2].l; ++m2, ++j)
            if (sp.betas[b].l == sp.betas[b2].l && m == m2)
              dmat[(static_cast<std::size_t>(a) * nmax + i) * nmax + j] = sp.dij[b * sp.nbeta() + b2];
      }
  }
  if (nspin_d == 2) dmat.insert(dmat.end(), dmat.begin(), dmat.begin() + dmat.size());  // the same for both spins
  init(channels, atoms, &dmat, with_single, projector_tile);
}

void NonlocalProjectors::set_qmat(const std::vector<double>& qmat) {
  if (nproj_ == 0) return;
  const std::size_t qsize = static_cast<std::size_t>(natoms_) * nmax_ * nmax_;
  LDFT_REQUIRE(qmat.size() == qsize, "overlap matrices have the wrong size");
  bool any = false;
  for (double v : qmat) any = any || v != 0.0;
  if (!any) return;
  LDFT_REQUIRE(!tiled_, "tiled projectors do not support an overlap");
  if (!d_qmat_) d_qmat_ = dev_.arena().alloc<double>(qsize);
  dev_.upload(d_qmat_, qmat.data(), qsize * sizeof(double));
  qmat_host_ = qmat;
  ++version_;
}

NonlocalProjectors::NonlocalProjectors(Device& dev, const PwBasis& basis, const BetaView* views,
                                       const std::vector<std::vector<ProjectorChannel>>& channels,
                                       const AtomList& atoms, int nspin_d, bool with_single, int projector_tile)
    : dev_(dev), basis_(basis), views_(views), npw_pad_(basis.npw_pad()), natoms_(atoms.natoms()), nspin_d_(nspin_d) {
  LDFT_REQUIRE(nspin_d == 1 || nspin_d == 2, "one or two spin blocks of coupling matrices");
  init(channels, atoms, nullptr, with_single, projector_tile);
}

void NonlocalProjectors::init(const std::vector<std::vector<ProjectorChannel>>& channels, const AtomList& atoms,
                              const std::vector<double>* dmat, bool with_single, int projector_tile) {
  tiled_ = projector_tile > 0;
  LDFT_REQUIRE(!tiled_ || (basis_.nk() == 1 && !basis_.gamma_half() && !with_single),
               "tiled projectors require one k-point and complex double wavefunctions");
  std::vector<i32> p_atom, p_beta, p_l, p_lm, p_local, a_off, a_n;
  for (int a = 0; a < natoms_; ++a) {
    const auto& ch = channels[atoms.species()[a]];
    a_off.push_back(static_cast<i32>(p_atom.size()));
    int local = 0;
    for (const ProjectorChannel& c : ch) {
      LDFT_REQUIRE(c.l >= 0 && c.l <= 3, "projector angular momentum " << c.l << " is not supported");
      for (int m = -c.l; m <= c.l; ++m) {
        p_atom.push_back(a);
        p_beta.push_back(c.table);
        p_l.push_back(c.l);
        p_lm.push_back(lm_index(c.l, m));
        p_local.push_back(local++);
        proj_atom_.push_back(a);
      }
    }
    a_n.push_back(local);
    nmax_ = std::max(nmax_, local);
  }
  atom_off_.assign(a_off.begin(), a_off.end());
  atom_n_.assign(a_n.begin(), a_n.end());
  nproj_ = static_cast<int>(p_atom.size());
  tile_capacity_ = plan_tiles(atom_n_, projector_tile, &tiles_);
  if (nproj_ == 0) return;

  Arena& ar = dev_.arena();
  auto put = [&](const std::vector<i32>& v) {
    i32* d = ar.alloc<i32>(v.size());
    dev_.upload(d, v.data(), v.size() * sizeof(i32));
    return d;
  };
  d_proj_atom_ = put(p_atom);
  d_proj_beta_ = put(p_beta);
  d_proj_l_ = put(p_l);
  d_proj_lm_ = put(p_lm);
  d_proj_local_ = put(p_local);
  d_atom_off_ = put(a_off);
  d_atom_n_ = put(a_n);
  const std::size_t dsize = static_cast<std::size_t>(nspin_d_) * natoms_ * nmax_ * nmax_;
  d_dmat_ = ar.alloc_zero<double>(dsize);
  if (dmat) {
    LDFT_REQUIRE(dmat->size() == dsize, "coupling matrices have the wrong size");
    dev_.upload(d_dmat_, dmat->data(), dsize * sizeof(double));
  }
  if (tiled_) {
    d_tile_ = ar.alloc<c64>(static_cast<i64>(tile_capacity_) * npw_pad_);
  } else {
    const i64 nt = static_cast<i64>(basis_.nk()) * nproj_ * npw_pad_;
    d_table_ = ar.alloc<c64>(nt);
    if (with_single) d_table32_ = ar.alloc<c32>(nt);
  }
  // the distinct (radial table, lm) pairs: a projector is its pair's shape times its atom's phase
  std::vector<i32> p_shape, s_first;
  for (int p = 0; p < nproj_; ++p) {
    std::size_t s = 0;
    while (s < s_first.size() && !(p_beta[s_first[s]] == p_beta[p] && p_lm[s_first[s]] == p_lm[p])) ++s;
    if (s == s_first.size()) s_first.push_back(p);
    p_shape.push_back(static_cast<i32>(s));
  }
  nshape_ = static_cast<int>(s_first.size());
  d_proj_shape_ = put(p_shape);
  const i64 ns = static_cast<i64>(basis_.nk()) * nshape_ * npw_pad_;
  if (tiled_) d_amplitude_ = ar.alloc<double>(ns);
  else d_shape_ = ar.alloc<c64>(ns);
  d_shape_first_ = put(s_first);
  if (!tiled_) d_moved_ = ar.alloc<i32>(std::max(natoms_, 1));
  compute_shapes(d_shape_first_);
  update(atoms);
}

void NonlocalProjectors::rebuild(const AtomList& atoms) {
  if (nproj_ == 0) return;
  LDFT_REQUIRE(!dress_, "rebuild: a dressed projector set follows its overlap's");
  compute_shapes(d_shape_first_);
  last_cart_.clear();  // (other k-points: every column)
  update(atoms);
}

void NonlocalProjectors::compute_shapes(const i32* first) {
  // shape[ik][s][g] = 4 pi / sqrt(Omega) beta_l(q) Y_lm(q) (-i)^l, q = k + G (zero on the padding)
  const int nk = basis_.nk(), nshape = nshape_, npw = npw_pad_;
  const double* kpg = basis_.d_kpg();
  const i32* fidx = basis_.d_fft_index();
  const BetaView* betas = views_;
  const i32* p_beta = d_proj_beta_;
  const i32* p_l = d_proj_l_;
  const i32* p_lm = d_proj_lm_;
  c64* shape = d_shape_;
  double* amplitude = d_amplitude_;
  const double pref = 4.0 * 3.14159265358979323846 / std::sqrt(basis_.lattice().volume());
  // real wavefunctions on half the sphere: the projectors are real functions as well (beta(-G) =
  // conj(beta(G)) with the factor (-i)^l), stored with the same scaling, sqrt(2) beta(G) for G != 0
  const bool half = basis_.gamma_half();
  parallel_for(dev_, static_cast<i64>(nk) * nshape * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const int p = first[(i / npw) % nshape];
    const int ik = static_cast<int>(i / (static_cast<i64>(npw) * nshape));
    const i64 kg = static_cast<i64>(ik) * npw + g;
    if (fidx[kg] < 0) {
      if (amplitude) amplitude[i] = 0.0;
      else shape[i] = c64{0.0, 0.0};
      return;
    }
    const double qx = kpg[3 * kg], qy = kpg[3 * kg + 1], qz = kpg[3 * kg + 2];
    const double q = sqrt(qx * qx + qy * qy + qz * qz);
    const int l = p_l[p];
    double ang;
    if (l == 0) {
      ang = 0.28209479177387814;
    } else if (q < 1e-10) {
      ang = 0.0;  // beta_l(q) Y_lm vanishes like q^l
    } else {
      double y[16];
      solid_harmonics(l, qx, qy, qz, y);
      ang = y[p_lm[p]];
      for (int j = 0; j < l; ++j) ang /= q;
    }
    const double amp = pref * table_eval(betas[p_beta[p]].table, q) * ang * (half && g > 0 ? 1.4142135623730951 : 1.0);
    if (amplitude) {
      // (-i)^l is real for even l and imaginary for odd l. Keep just its signed component.
      amplitude[i] = (l == 1 || l == 2) ? -amp : amp;
      return;
    }
    switch (l & 3) {  // (-i)^l
      case 0: shape[i] = c64{amp, 0.0}; break;
      case 1: shape[i] = c64{0.0, -amp}; break;
      case 2: shape[i] = c64{-amp, 0.0}; break;
      default: shape[i] = c64{0.0, amp}; break;
    }
  });
}

void NonlocalProjectors::set_dmat(const std::vector<double>& dmat) {
  if (nproj_ == 0) return;
  const std::size_t dsize = static_cast<std::size_t>(nspin_d_) * natoms_ * nmax_ * nmax_;
  LDFT_REQUIRE(dmat.size() == dsize, "coupling matrices have the wrong size");
  dev_.upload(d_dmat_, dmat.data(), dsize * sizeof(double));
}

void NonlocalProjectors::write_columns(const double* cart, c64* table, c32* t32, const i32* sel, int nat) {
  // table[ik][p][g] = shape of p times exp(-i (k + G).r_a): one phase per atom and plane wave for all of
  // the atom's projectors, and the single-precision copy in the same pass (the radial tables, harmonics
  // and a phase per projector took 2.8 ms of a Si64 MD frame on an RTX 4000 Ada)
  const int nk = basis_.nk(), nproj = nproj_, npw = npw_pad_, nshape = nshape_;
  const double* kpg = basis_.d_kpg();
  const i32* fidx = basis_.d_fft_index();
  const i32* a_off = d_atom_off_;
  const i32* a_n = d_atom_n_;
  const i32* p_shape = d_proj_shape_;
  const c64* shape = d_shape_;
  parallel_for(dev_, static_cast<i64>(nk) * nat * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const int j = static_cast<int>((i / npw) % nat);
    const int a = sel ? sel[j] : j;
    const int ik = static_cast<int>(i / (static_cast<i64>(npw) * nat));
    const int np = a_n[a];
    if (np == 0) return;
    const i64 kg = static_cast<i64>(ik) * npw + g;
    c64 ph{0.0, 0.0};  // (the shapes are zero on the padding)
    if (fidx[kg] >= 0) {
      double sn, cs;
      sincos(-(kpg[3 * kg] * cart[3 * a] + kpg[3 * kg + 1] * cart[3 * a + 1] + kpg[3 * kg + 2] * cart[3 * a + 2]), &sn, &cs);
      ph = c64{cs, sn};
    }
    for (int p = a_off[a]; p < a_off[a] + np; ++p) {
      const i64 t = (static_cast<i64>(ik) * nproj + p) * npw + g;
      const c64 v = shape[(static_cast<i64>(ik) * nshape + p_shape[p]) * npw + g] * ph;
      table[t] = v;
      if (t32) t32[t] = c32{static_cast<float>(v.re), static_cast<float>(v.im)};
    }
  });
}

const c64* NonlocalProjectors::tile_table(const Tile& tile) const {
  LDFT_REQUIRE(basis_.nk() == 1 && !basis_.gamma_half() && channels_ == 1,
               "projector tiles require a single complex k-point");
  if (!tiled_) return d_table_;
  if (loaded_first_ == tile.first) return d_tile_;

  // One phase for all channels on the same atom and G. The shape and k+G are zero on padding.
  const int first = tile.first, npw = npw_pad_;
  const int a0 = proj_atom_[first], na = proj_atom_[first + tile.count - 1] + 1 - a0;
  const double* cart = d_cart_;
  const double* kpg = basis_.d_kpg();
  const double* amplitude = d_amplitude_;
  const i32 *off = d_atom_off_, *count = d_atom_n_, *shape = d_proj_shape_, *l = d_proj_l_;
  c64* table = d_tile_;
  parallel_for(dev_, static_cast<i64>(na) * npw, [=] __device__(i64 i) {
    const int a = a0 + static_cast<int>(i / npw);
    if (!count[a]) return;
    const int g = static_cast<int>(i % npw);
    const double* q = kpg + 3 * static_cast<i64>(g);
    const double* r = cart + 3 * a;
    double sn, cs;
    sincos(-(q[0] * r[0] + q[1] * r[1] + q[2] * r[2]), &sn, &cs);
    for (int p = off[a]; p < off[a] + count[a]; ++p) {
      const double v = amplitude[static_cast<i64>(shape[p]) * npw + g];
      table[static_cast<i64>(p - first) * npw + g] = (l[p] & 1) ? c64{-sn * v, cs * v} : c64{cs * v, sn * v};
    }
  });
  loaded_first_ = first;
  return table;
}

const c64* NonlocalProjectors::project_tile(const Tile& tile, const c64* psi, c64* p, c64* dp,
                                           int nband, int spin) const {
  const c64* table = tile_table(tile);
  const int n = tile.count, npw = npw_pad_;
  gemm_batched(dev_, 'C', 'N', n, nband, npw, c64{1, 0}, table, npw, static_cast<i64>(npw) * n,
               psi, npw, static_cast<i64>(npw) * nband, c64{0, 0}, p, n, static_cast<i64>(n) * nband, 1);
  if (dp) apply_d_tile(tile, p, dp, nband, spin);
  return table;
}

void NonlocalProjectors::update(const AtomList& atoms) {
  if (nproj_ == 0) return;
  // Only the columns of atoms that moved since the last update (a phonon or finite-difference displacement,
  // one atom of a relaxation): the eighth review measured 12.8 -> 3.7 ms on Si64 for one atom. The lattice
  // and the k-points are those of the last update (rebuild() and assign_table() start over); a dressed set
  // mixes every atom's columns through its overlap and is redone whole.
  const std::vector<Vec3>& now = atoms.cart();
  std::vector<i32> moved;
  const bool partial = !dress_ && last_cart_.size() == now.size();
  if (partial)
    for (int a = 0; a < natoms_; ++a)
      if (now[a][0] != last_cart_[a][0] || now[a][1] != last_cart_[a][1] || now[a][2] != last_cart_[a][2])
        moved.push_back(a);
  if (tiled_) d_cart_ = atoms.d_cart();
  last_cart_ = now;
  if (partial && moved.empty()) return;
  ++version_;
  if (tiled_) {
    loaded_first_ = -1;
    return;
  }
  const bool some = partial && static_cast<int>(moved.size()) < natoms_;
  if (some) dev_.upload(d_moved_, moved.data(), moved.size() * sizeof(i32));
  const i32* sel = some ? d_moved_ : nullptr;
  ++updates_;
  moved_columns_ += some ? static_cast<i64>(moved.size()) : natoms_;
  write_columns(atoms.d_cart(), d_table_, dress_ ? nullptr : d_table32_, sel, some ? static_cast<int>(moved.size()) : natoms_);
  if (dress_) {
    dress_table();
    if (d_table32_) convert_complex(dev_, d_table_, d_table32_, static_cast<i64>(basis_.nk()) * nproj_ * npw_pad_);
  }
}

void NonlocalProjectors::set_channels(int nchan) {
  LDFT_REQUIRE(nchan >= 1 && !dress_ && !d_qmat_ && !tiled_, "projector channels: resident norm-conserving sets only");
  if (nproj_ == 0 || nchan == channels_) return;
  const i64 nt = static_cast<i64>(nchan) * basis_.nk() * nproj_ * npw_pad_;
  d_table_ = dev_.arena().alloc<c64>(nt);
  if (d_table32_) d_table32_ = dev_.arena().alloc<c32>(nt);
  channels_ = nchan;
  last_cart_.clear();
}

void NonlocalProjectors::update_channels(const std::vector<const AtomList*>& frames) {
  if (nproj_ == 0) return;
  LDFT_REQUIRE(!tiled_ && static_cast<int>(frames.size()) == channels_, "update_channels: one resident frame per channel");
  const i64 per = static_cast<i64>(basis_.nk()) * nproj_ * npw_pad_;
  for (int c = 0; c < channels_; ++c) {
    LDFT_REQUIRE(frames[c]->natoms() == natoms_, "update_channels: the frames have other atoms");
    write_columns(frames[c]->d_cart(), d_table_ + c * per, d_table32_ ? d_table32_ + c * per : nullptr, nullptr, natoms_);
  }
  ++version_;
  last_cart_.clear();
}

void NonlocalProjectors::assign_table(const c64* table) {
  const i64 nt = static_cast<i64>(basis_.nk()) * nproj_ * npw_pad_;
  if (nt == 0) return;
  LDFT_REQUIRE(!dress_ && !tiled_, "assign_table requires undressed resident projectors");
  ++version_;
  last_cart_.clear();  // (the next update() writes every column)
  dev_.copy(d_table_, table, static_cast<std::size_t>(nt) * sizeof(c64));
  if (d_table32_) convert_complex(dev_, d_table_, d_table32_, nt);
}

void NonlocalProjectors::dress_with_overlap(const NonlocalProjectors* beta) {
  if (!beta || nproj_ == 0 || beta->nproj() == 0 || !beta->has_overlap()) return;
  LDFT_REQUIRE(&beta->basis() == &basis_, "the overlap's projectors live on another basis");
  LDFT_REQUIRE(!dress_, "the projectors are dressed already");
  LDFT_REQUIRE(!tiled_, "tiled projectors do not support overlap dressing");
  const i64 nt = static_cast<i64>(basis_.nk()) * nproj_ * npw_pad_;
  dress_ = beta;
  d_plain_ = dev_.arena().alloc<c64>(nt);
  d_bphi_ = dev_.arena().alloc<c64>(static_cast<i64>(basis_.nk()) * nproj_ * beta->nproj());
  dress_table();
  if (d_table32_) convert_complex(dev_, d_table_, d_table32_, nt);
}

void NonlocalProjectors::dress_table() {
  const int nk = basis_.nk(), np = nproj_, nb = dress_->nproj(), npw = npw_pad_;
  const bool real = basis_.gamma_half();
  const i64 sbp = static_cast<i64>(nb) * np;
  dev_.copy(d_plain_, d_table_, static_cast<std::size_t>(nk) * np * npw * sizeof(c64));
  // B^H phi (real products on the half sphere), then S phi = phi + B (q B^H phi)
  wave_gemm(dev_, real, 'C', 'N', nb, np, npw, c64{1.0, 0.0}, dress_->d_table(), npw, dress_->table_stride(), d_plain_,
            npw, table_stride(), c64{0.0, 0.0}, d_bphi_, nb, sbp, nk);
  ArenaScope scope(dev_.arena());
  c64* qb = dev_.arena().alloc<c64>(static_cast<i64>(nk) * sbp);
  dress_->apply_q(d_bphi_, qb, static_cast<i64>(nk) * np, np);
  wave_gemm(dev_, real, 'N', 'N', npw, np, nb, c64{1.0, 0.0}, dress_->d_table(), npw, dress_->table_stride(), qb, nb,
            sbp, c64{1.0, 0.0}, d_table_, npw, table_stride(), nk);
}

void NonlocalProjectors::gradient_table(const AtomList& atoms, c64* out) const {
  if (nproj_ == 0) return;
  LDFT_REQUIRE(!basis_.gamma_half(), "gradient_table: complex wavefunctions on the full sphere");
  const int nk = basis_.nk(), nproj = nproj_, npw = npw_pad_;
  const double* kpg = basis_.d_kpg();
  const i32* fidx = basis_.d_fft_index();
  const double* cart = atoms.d_cart();
  const BetaView* betas = views_;
  const i32* p_atom = d_proj_atom_;
  const i32* p_beta = d_proj_beta_;
  const i32* p_l = d_proj_l_;
  const i32* p_lm = d_proj_lm_;
  const double pref = 4.0 * 3.14159265358979323846 / std::sqrt(basis_.lattice().volume());
  const i64 stride = static_cast<i64>(nk) * nproj * npw;
  parallel_for(dev_, stride, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const int p = static_cast<int>((i / npw) % nproj);
    const int ik = static_cast<int>(i / (static_cast<i64>(npw) * nproj));
    const i64 kg = static_cast<i64>(ik) * npw + g;
    if (fidx[kg] < 0) {
      for (int a = 0; a < 3; ++a) out[a * stride + i] = c64{0.0, 0.0};
      return;
    }
    const double qv[3] = {kpg[3 * kg], kpg[3 * kg + 1], kpg[3 * kg + 2]};
    const double q = sqrt(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2]);
    const int l = p_l[p];
    double drad;
    const double rad = table_eval(betas[p_beta[p]].table, q, &drad);
    double df[3] = {0.0, 0.0, 0.0};
    if (q > 1e-10) {
      double y[16], dy[48];
      solid_harmonics(l, qv[0], qv[1], qv[2], y);
      solid_harmonics_grad(l, qv[0], qv[1], qv[2], dy);
      double ql = 1.0;
      for (int j = 0; j < l; ++j) ql *= q;
      const double c = rad / ql, dc = (drad - l * rad / q) / ql;
      const int lm = p_lm[p];
      for (int a = 0; a < 3; ++a) df[a] = dc * qv[a] / q * y[lm] + c * dy[3 * lm + a];
    } else if (l == 1) {
      // The GIPAW velocity needs the derivative, not the value, at Gamma.
      // j_1(qr) = qr/3 + O(q^3), so beta_1(q) Y_1m = beta'_1(0) R_1m
      // to first order. Dropping this term makes the CG RHS jump at q=0.
      double dy[12];
      solid_harmonics_grad(1, 0.0, 0.0, 0.0, dy);
      for (int a = 0; a < 3; ++a) df[a] = drad * dy[3 * p_lm[p] + a];
    }
    const int at = p_atom[p];
    double sn, cs;
    sincos(-(qv[0] * cart[3 * at] + qv[1] * cart[3 * at + 1] + qv[2] * cart[3 * at + 2]), &sn, &cs);
    c64 v;
    switch (l & 3) {  // (-i)^l exp(-i (k + G).r_a)
      case 0: v = c64{cs, sn}; break;
      case 1: v = c64{sn, -cs}; break;
      case 2: v = c64{-cs, -sn}; break;
      default: v = c64{-sn, cs}; break;
    }
    for (int a = 0; a < 3; ++a) out[a * stride + i] = v * (pref * df[a]);
  });
}

void NonlocalProjectors::contract_strain(const AtomList& atoms, const c64* y, int nspin, double* out6) const {
  for (int c = 0; c < 6; ++c) out6[c] = 0.0;
  if (nproj_ == 0) return;
  const int nk = basis_.nk(), nproj = nproj_, npw = npw_pad_;
  const double* kpg = basis_.d_kpg();
  const i32* fidx = basis_.d_fft_index();
  const double* cart = atoms.d_cart();
  const BetaView* betas = views_;
  const i32* p_atom = d_proj_atom_;
  const i32* p_beta = d_proj_beta_;
  const i32* p_l = d_proj_l_;
  const i32* p_lm = d_proj_lm_;
  const double pref = 4.0 * 3.14159265358979323846 / std::sqrt(basis_.lattice().volume());
  const bool half = basis_.gamma_half();  // the scaling of the half sphere, as in update()
  const i64 stride = static_cast<i64>(nk) * nproj * npw;
  const auto sum = reduce_sum<6>(dev_, stride, [=] __device__(i64 i, double* acc) {
    const int g = static_cast<int>(i % npw);
    const int p = static_cast<int>((i / npw) % nproj);
    const int ik = static_cast<int>(i / (static_cast<i64>(npw) * nproj));
    const i64 kg = static_cast<i64>(ik) * npw + g;
    if (fidx[kg] < 0) return;
    const double qv[3] = {kpg[3 * kg], kpg[3 * kg + 1], kpg[3 * kg + 2]};
    const double q = sqrt(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2]);
    const int l = p_l[p];
    double drad;
    const double rad = table_eval(betas[p_beta[p]].table, q, &drad);
    // f(q) = rad(|q|) / |q|^l * R_lm(q) and its gradient
    double f = 0.0, df[3] = {0.0, 0.0, 0.0};
    if (q > 1e-10) {
      double y[16], dy[48];
      solid_harmonics(l, qv[0], qv[1], qv[2], y);
      solid_harmonics_grad(l, qv[0], qv[1], qv[2], dy);
      double ql = 1.0;
      for (int j = 0; j < l; ++j) ql *= q;
      const double c = rad / ql;                    // rad / q^l
      const double dc = (drad - l * rad / q) / ql;  // d/dq of rad / q^l
      const int lm = p_lm[p];
      f = c * y[lm];
      for (int a = 0; a < 3; ++a) df[a] = dc * qv[a] / q * y[lm] + c * dy[3 * lm + a];
    } else if (l == 0) {
      f = rad * 0.28209479177387814;
    }
    const int at = p_atom[p];
    const double ph = -(qv[0] * cart[3 * at] + qv[1] * cart[3 * at + 1] + qv[2] * cart[3 * at + 2]);
    double sn, cs;
    sincos(ph, &sn, &cs);
    c64 v;
    switch (l & 3) {
      case 0: v = c64{cs, sn}; break;
      case 1: v = c64{sn, -cs}; break;
      case 2: v = c64{-cs, -sn}; break;
      default: v = c64{-sn, cs}; break;
    }
    c64 w = y[i];
    if (nspin == 2) w = w + y[stride + i];
    const double factor =
        2.0 * pref * (half && g > 0 ? 1.4142135623730951 : 1.0) * (v.re * w.re + v.im * w.im);
    const int row[6] = {0, 1, 2, 1, 0, 0}, col[6] = {0, 1, 2, 2, 2, 1};
    for (int c = 0; c < 6; ++c) {
      const int ea = row[c], eb = col[c];
      acc[c] += factor * (-(ea == eb ? 0.5 * f : 0.0) - 0.5 * (qv[eb] * df[ea] + qv[ea] * df[eb]));
    }
  });
  for (int c = 0; c < 6; ++c) out6[c] = sum[c];
}

namespace {

template <class R>
void apply_d_block(Device& dev, const NonlocalProjectors& nl, const Cplx<R>* p, Cplx<R>* dp, i64 nvec,
                   int nband, int first, int count, int spin0) {
  const int nmax = nl.nmax(), nk = nl.basis().nk(), nspin_d = nl.nspin_d(), natoms = nl.natoms();
  const i32* p_atom = nl.d_proj_atom_list();
  const i32* p_local = nl.d_proj_local_list();
  const i32* a_off = nl.d_atom_offset();
  const i32* a_n = nl.d_atom_count();
  const double* dmat = nl.d_dmat();
  parallel_for(dev, nvec * count, [=] __device__(i64 i) {
    const int q = first + static_cast<int>(i % count);
    const i64 w = i / count;
    const int spin = nspin_d == 1 ? 0 : spin0 + static_cast<int>((w / nband) / nk);
    const int a = p_atom[q];
    const double* row = dmat + ((static_cast<i64>(spin) * natoms + a) * nmax + p_local[q]) * nmax;
    const Cplx<R>* pv = p + w * count + (a_off[a] - first);
    Cplx<R> s{0, 0};
    for (int j = 0; j < a_n[a]; ++j) s += pv[j] * static_cast<R>(row[j]);
    dp[i] = s;
  });
}

}  // namespace

template <class R>
void NonlocalProjectors::apply_d(const Cplx<R>* p, Cplx<R>* dp, i64 nvec, int nband) const {
  if (nproj_ == 0) return;
  apply_d_block(dev_, *this, p, dp, nvec, nband, 0, nproj_, 0);
}

void NonlocalProjectors::apply_d_tile(const Tile& tile, const c64* p, c64* dp, int nband, int spin) const {
  LDFT_REQUIRE(spin == 0 || spin == 1, "invalid projector spin " << spin);
  apply_d_block(dev_, *this, p, dp, nband, nband, tile.first, tile.count, spin);
}

template <class R>
void NonlocalProjectors::apply_q(const Cplx<R>* p, Cplx<R>* qp, i64 nvec, int nband) const {
  (void)nband;
  if (nproj_ == 0 || !d_qmat_) return;
  const int nproj = nproj_, nmax = nmax_;
  const i32* p_atom = d_proj_atom_;
  const i32* p_local = d_proj_local_;
  const i32* a_off = d_atom_off_;
  const i32* a_n = d_atom_n_;
  const double* qmat = d_qmat_;
  parallel_for(dev_, nvec * nproj, [=] __device__(i64 i) {
    const int q = static_cast<int>(i % nproj);
    const i64 w = i / nproj;
    const int a = p_atom[q];
    const double* row = qmat + (static_cast<i64>(a) * nmax + p_local[q]) * nmax;
    const Cplx<R>* pv = p + w * nproj + a_off[a];
    Cplx<R> s{0, 0};
    for (int j = 0; j < a_n[a]; ++j) s += pv[j] * static_cast<R>(row[j]);
    qp[i] = s;
  });
}

template void NonlocalProjectors::apply_q<double>(const c64*, c64*, i64, int) const;
template void NonlocalProjectors::apply_q<float>(const c32*, c32*, i64, int) const;
template void NonlocalProjectors::apply_d<double>(const c64*, c64*, i64, int) const;
template void NonlocalProjectors::apply_d<float>(const c32*, c32*, i64, int) const;

}  // namespace ldft
