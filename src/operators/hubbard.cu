#include "operators/hubbard.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/special.hpp"

namespace ldft {
namespace {

std::vector<std::vector<ProjectorChannel>> hubbard_channels(const SpeciesTables& tables,
                                                            const std::vector<Species>& species,
                                                            const std::vector<int>& shell) {
  LDFT_REQUIRE(shell.size() == species.size(), "one Hubbard shell entry per species");
  std::vector<std::vector<ProjectorChannel>> ch(species.size());
  for (std::size_t s = 0; s < species.size(); ++s) {
    if (shell[s] < 0) continue;
    LDFT_REQUIRE(shell[s] < static_cast<int>(species[s].wfcs.size()),
                 "species " << s << " has no atomic wavefunction " << shell[s]);
    ch[s].push_back({tables.wfc_offset(static_cast<int>(s)) + shell[s], species[s].wfcs[shell[s]].l});
  }
  return ch;
}

}  // namespace

HubbardU::HubbardU(Device& dev, const PwBasis& basis, const SpeciesTables& tables, const std::vector<Species>& species,
                   const AtomList& atoms, const std::vector<int>& shell, const std::vector<double>& u, int nspin,
                   bool with_single, bool ortho, int projector_tile)
    : dev_(dev),
      basis_(basis),
      nspin_(nspin),
      natoms_(atoms.natoms()),
      proj_(dev, basis, tables.d_wfcs(), hubbard_channels(tables, species, shell), atoms, nspin, with_single,
            projector_tile) {
  LDFT_REQUIRE(!projector_tile || !ortho, "streamed DFT+U needs atomic projectors");
  LDFT_REQUIRE(u.size() == species.size(), "one Hubbard U per species");
  for (int a = 0; a < natoms_; ++a) {
    const int s = atoms.species()[a];
    species_of_atom_.push_back(s);
    u_atom_.push_back(shell[s] >= 0 ? u[s] : 0.0);
    occ_atom_.push_back(shell[s] >= 0 ? species[s].wfcs[shell[s]].occupation : 0.0);
    l_atom_.push_back(shell[s] >= 0 ? species[s].wfcs[shell[s]].l : -1);
  }
  LDFT_REQUIRE(proj_.nproj() > 0, "DFT+U: no atom carries a Hubbard shell");
  if (ortho) {
    ortho_ = std::make_unique<OrthoAtomic>(dev, basis, tables, species, atoms, shell);
    ortho_->build(atoms, proj_);
  }
}

HubbardU::~HubbardU() = default;

void HubbardU::set_overlap(const NonlocalProjectors* beta, const AtomList& atoms) {
  if (ortho_) {
    ortho_->set_overlap(beta);
    ortho_->build(atoms, proj_);
  } else {
    proj_.dress_with_overlap(beta);
  }
}

void HubbardU::update(const AtomList& atoms) {
  if (ortho_) ortho_->build(atoms, proj_);
  else proj_.update(atoms);
}

template <class R>
void HubbardU::occupations(const Cplx<R>* psi, const double* weight, int nband, std::vector<double>& ns) const {
  ScopedTimer timer(dev_, "Hubbard occupations");
  const int nk = basis_.nk(), npw = basis_.npw_pad(), nproj = proj_.nproj(), nm = nmax(), natoms = natoms_;
  const i64 per_spin = static_cast<i64>(nk) * nband, nvec = nspin_ * per_spin;
  const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
  ArenaScope scope(dev_.arena());
  Cplx<R>* p = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  const Cplx<R>* table = proj_.table<R>();
  LDFT_REQUIRE(table != nullptr, "Hubbard projectors were not built in this precision");
  for (int s = 0; s < nspin_; ++s)
    // (real wavefunctions on the half sphere: the real product with the weights of wave_gemm)
    wave_gemm(dev_, basis_.gamma_half(), 'C', 'N', nproj, nband, npw, Cplx<R>{1, 0}, table, npw, proj_.table_stride(),
              psi + s * nk * sx, npw, sx, Cplx<R>{0, 0}, p + s * nk * sp, nproj, sp, nk);
  const i64 rows = static_cast<i64>(size());
  double* d_ns = dev_.arena().alloc<double>(rows);
  const i32* a_off = proj_.d_atom_offset();
  const i32* a_n = proj_.d_atom_count();
  reduce_rows(dev_, rows, per_spin, [=] __device__(i64 row, i64 c) {
    const int mp = static_cast<int>(row % nm), m = static_cast<int>((row / nm) % nm);
    const int a = static_cast<int>((row / (nm * nm)) % natoms);
    const i64 spin = row / (static_cast<i64>(nm) * nm * natoms);
    if (m >= a_n[a] || mp >= a_n[a]) return 0.0;
    const i64 w = spin * per_spin + c;
    const Cplx<R> pm = p[w * nproj + a_off[a] + m], pmp = p[w * nproj + a_off[a] + mp];
    return weight[w] * (static_cast<double>(pm.re) * pmp.re + static_cast<double>(pm.im) * pmp.im);
  }, d_ns);
  ns.resize(size());
  dev_.download(ns.data(), d_ns, ns.size() * sizeof(double));
  // per spin, and exactly symmetric
  const double scale = nspin_ == 1 ? 0.5 : 1.0;
  for (std::size_t blk = 0; blk < ns.size() / (nm * nm); ++blk) {
    double* b = ns.data() + blk * nm * nm;
    for (int i = 0; i < nm; ++i)
      for (int j = i; j < nm; ++j) b[i * nm + j] = b[j * nm + i] = 0.5 * scale * (b[i * nm + j] + b[j * nm + i]);
  }
}

void HubbardU::add_channel(std::vector<double>& ns, const c64* psi, const double* weight, int nband, int spin,
                           int band_tile) const {
  LDFT_REQUIRE(ns.size() == size() && spin >= 0 && spin < nspin_ && band_tile > 0 && nband >= 0,
               "invalid streamed Hubbard occupation dimensions");
  LDFT_REQUIRE(basis_.nk() == 1 && !basis_.gamma_half() && !ortho_ && !proj_.overlap_set(),
               "streamed Hubbard occupations need one complex k-point and atomic NC projectors");
  if (nband == 0) return;
  ScopedTimer timer(dev_, "Hubbard occupations");
  ArenaScope scope(dev_.arena());
  const int nm = nmax(), npw = basis_.npw_pad(), capacity = proj_.tile_capacity();
  const i64 rows = static_cast<i64>(proj_.nproj()) * nm;
  // A row per actual shell projector, not per atom. In particular a single Fe in a
  // metal slab needs only five length-five rows per spin, independent of slab size.
  c64* p = dev_.arena().alloc<c64>(static_cast<i64>(capacity) * std::min(nband, band_tile));
  double* part = nband > band_tile ? dev_.arena().alloc<double>(static_cast<i64>(capacity) * nm) : nullptr;
  double* block = dev_.arena().alloc<double>(rows);
  const i32* local = proj_.d_proj_local_list();
  for (const auto& t : proj_.tiles()) {
    const int first = t.first, count = t.count;
    const i64 nr = static_cast<i64>(count) * nm;
    double* sum = block + static_cast<i64>(first) * nm;
    for (int b = 0; b < nband; b += band_tile) {
      const int nb = std::min(nband - b, band_tile);
      proj_.project_tile(t, psi + static_cast<i64>(b) * npw, p, nullptr, nb, spin);
      // The atom-aligned tile contains the entire shell. Compute its lower triangle;
      // take Re for the time-reversal partner, not the magnitude of the projection.
      reduce_rows(dev_, nr, nb, [=] __device__(i64 row, i64 j) {
        const int q = static_cast<int>(row / nm), mp = static_cast<int>(row % nm);
        const int m = local[first + q];
        if (mp > m) return 0.0;
        const c64 a = p[j * count + q], c = p[j * count + q - m + mp];
        return weight[b + j] * (a.re * c.re + a.im * c.im);
      }, b == 0 ? sum : part);
      if (b != 0) parallel_for(dev_, nr, [=] __device__(i64 i) { sum[i] += part[i]; });
    }
  }
  std::vector<double> matrix(rows);
  dev_.download(matrix.data(), block, matrix.size() * sizeof(double));
  const double scale = nspin_ == 1 ? 0.5 : 1.0;
  for (int q = 0; q < proj_.nproj(); ++q) {
    const int a = proj_.proj_atom()[q], m = q - proj_.atom_offset()[a];
    double* dst = ns.data() + (static_cast<i64>(spin) * natoms_ + a) * nm * nm;
    for (int mp = 0; mp <= m; ++mp) {
      const double v = scale * matrix[static_cast<i64>(q) * nm + mp];
      dst[m * nm + mp] += v;
      if (m != mp) dst[mp * nm + m] += v;
    }
  }
}

void HubbardU::set_symmetry(const Symmetry& sym, const Lattice& lat) {
  sym_image_.clear();
  sym_d_.clear();
  if (sym.nops() <= 1) return;
  const int nm = nmax();
  // sample directions for the fit of D: more than 2l + 1 of them, fixed
  const int npts = 24;
  double pts[24][3];
  for (int i = 0; i < npts; ++i) {
    const double z = -1.0 + 2.0 * (i + 0.5) / npts, phi = 2.399963229728653 * i;  // golden-angle spiral
    const double rho = std::sqrt(1.0 - z * z);
    pts[i][0] = rho * std::cos(phi);
    pts[i][1] = rho * std::sin(phi);
    pts[i][2] = z;
  }
  for (int op = 0; op < sym.nops(); ++op) {
    const Mat3 r = sym.rotation(lat, op);
    std::vector<int> image(natoms_);
    std::vector<double> dall(static_cast<std::size_t>(natoms_) * nm * nm, 0.0);
    for (int a = 0; a < natoms_; ++a) {
      image[a] = sym.image(op, a);
      const int l = l_atom_[a];
      if (l < 0) continue;
      const int deg = 2 * l + 1, off = l * l;
      // least squares for Y_m(R^T x_i) = sum_m' D_m'm Y_m'(x_i): normal equations (A^T A) D = A^T B
      std::vector<double> ata(deg * deg, 0.0), atb(deg * deg, 0.0);
      for (int i = 0; i < npts; ++i) {
        double y[16], yr[16];
        solid_harmonics(l, pts[i][0], pts[i][1], pts[i][2], y);
        double xr[3];
        for (int c = 0; c < 3; ++c) xr[c] = r.m[0][c] * pts[i][0] + r.m[1][c] * pts[i][1] + r.m[2][c] * pts[i][2];
        solid_harmonics(l, xr[0], xr[1], xr[2], yr);
        for (int p = 0; p < deg; ++p)
          for (int q = 0; q < deg; ++q) {
            ata[p * deg + q] += y[off + p] * y[off + q];
            atb[p * deg + q] += y[off + p] * yr[off + q];
          }
      }
      // Gauss-Jordan on the small symmetric positive definite system
      std::vector<double> d(atb);
      for (int c = 0; c < deg; ++c) {
        const double piv = ata[c * deg + c];
        LDFT_REQUIRE(std::fabs(piv) > 1e-10, "DFT+U: rotation matrices of the harmonics could not be fitted");
        for (int q = 0; q < deg; ++q) {
          ata[c * deg + q] /= piv;
          d[c * deg + q] /= piv;
        }
        for (int rr = 0; rr < deg; ++rr) {
          if (rr == c) continue;
          const double fac = ata[rr * deg + c];
          for (int q = 0; q < deg; ++q) {
            ata[rr * deg + q] -= fac * ata[c * deg + q];
            d[rr * deg + q] -= fac * d[c * deg + q];
          }
        }
      }
      for (int p = 0; p < deg; ++p)
        for (int q = 0; q < deg; ++q) dall[(static_cast<std::size_t>(a) * nm + p) * nm + q] = d[p * deg + q];
    }
    sym_image_.push_back(std::move(image));
    sym_d_.push_back(std::move(dall));
  }
}

void HubbardU::symmetrize(std::vector<double>& ns) const {
  if (sym_image_.empty()) return;
  LDFT_REQUIRE(ns.size() == size(), "Hubbard occupations have the wrong size");
  const int nm = nmax(), nops = static_cast<int>(sym_image_.size());
  const std::vector<int>& count = proj_.atom_count();
  std::vector<double> out(ns.size(), 0.0), tmp(nm * nm);
  for (int spin = 0; spin < nspin_; ++spin)
    for (int op = 0; op < nops; ++op)
      for (int a = 0; a < natoms_; ++a) {
        const int deg = count[a];
        if (deg == 0) continue;
        const int b = sym_image_[op][a];
        LDFT_REQUIRE(count[b] == deg, "DFT+U: a symmetry operation maps atoms with different shells");
        const double* n = ns.data() + (static_cast<std::size_t>(spin) * natoms_ + a) * nm * nm;
        const double* d = sym_d_[op].data() + static_cast<std::size_t>(a) * nm * nm;
        double* o = out.data() + (static_cast<std::size_t>(spin) * natoms_ + b) * nm * nm;
        // o += D n D^T / nops
        for (int p = 0; p < deg; ++p)
          for (int q = 0; q < deg; ++q) {
            double t = 0.0;
            for (int k = 0; k < deg; ++k) t += d[p * nm + k] * n[k * nm + q];
            tmp[p * nm + q] = t;
          }
        for (int p = 0; p < deg; ++p)
          for (int q = 0; q < deg; ++q) {
            double t = 0.0;
            for (int k = 0; k < deg; ++k) t += tmp[p * nm + k] * d[q * nm + k];
            o[p * nm + q] += t / nops;
          }
      }
  // exactly symmetric again
  for (std::size_t blk = 0; blk < out.size() / (nm * nm); ++blk) {
    double* b = out.data() + blk * nm * nm;
    for (int i = 0; i < nm; ++i)
      for (int j = i; j < nm; ++j) b[i * nm + j] = b[j * nm + i] = 0.5 * (b[i * nm + j] + b[j * nm + i]);
  }
  ns = std::move(out);
}

std::vector<double> HubbardU::starting_occupations(const std::vector<double>& start_mag) const {
  const int nm = nmax();
  std::vector<double> ns(size(), 0.0);
  const std::vector<int>& count = proj_.atom_count();
  for (int a = 0; a < natoms_; ++a) {
    const int deg = count[a];
    if (deg == 0) continue;
    const int s = species_of_atom_[a];
    const double mag = s < static_cast<int>(start_mag.size()) ? start_mag[s] : 0.0;
    double up = occ_atom_[a] / (2.0 * deg), dn = up;
    if (nspin_ == 2 && std::fabs(mag) > 1e-8) {
      const double major = std::min(occ_atom_[a], static_cast<double>(deg)) / deg;
      const double minor = std::max(occ_atom_[a] - deg, 0.0) / deg;
      up = mag > 0.0 ? major : minor;
      dn = mag > 0.0 ? minor : major;
    }
    for (int spin = 0; spin < nspin_; ++spin)
      for (int m = 0; m < deg; ++m)
        ns[((static_cast<std::size_t>(spin) * natoms_ + a) * nm + m) * nm + m] = spin == 0 ? up : dn;
  }
  return ns;
}

double HubbardU::energy(const std::vector<double>& ns) const {
  LDFT_REQUIRE(ns.size() == size(), "Hubbard occupations have the wrong size");
  const int nm = nmax();
  const std::vector<int>& count = proj_.atom_count();
  double e = 0.0;
  for (int spin = 0; spin < nspin_; ++spin)
    for (int a = 0; a < natoms_; ++a) {
      const double* n = ns.data() + (static_cast<std::size_t>(spin) * natoms_ + a) * nm * nm;
      double tr = 0.0, tr2 = 0.0;
      for (int i = 0; i < count[a]; ++i) {
        tr += n[i * nm + i];
        for (int j = 0; j < count[a]; ++j) tr2 += n[i * nm + j] * n[j * nm + i];
      }
      e += 0.5 * u_atom_[a] * (tr - tr2);
    }
  return nspin_ == 1 ? 2.0 * e : e;
}

std::vector<double> HubbardU::potential(const std::vector<double>& ns) const {
  LDFT_REQUIRE(ns.size() == size(), "Hubbard occupations have the wrong size");
  const int nm = nmax();
  const std::vector<int>& count = proj_.atom_count();
  std::vector<double> v(size(), 0.0);
  for (int spin = 0; spin < nspin_; ++spin)
    for (int a = 0; a < natoms_; ++a) {
      const std::size_t off = (static_cast<std::size_t>(spin) * natoms_ + a) * nm * nm;
      for (int i = 0; i < count[a]; ++i)
        for (int j = 0; j < count[a]; ++j)
          v[off + i * nm + j] = u_atom_[a] * ((i == j ? 0.5 : 0.0) - ns[off + j * nm + i]);
    }
  return v;
}

void HubbardU::set_potential(const std::vector<double>& ns) { proj_.set_dmat(potential(ns)); }

double HubbardU::potential_dot(const std::vector<double>& ns_pot, const std::vector<double>& ns) const {
  const std::vector<double> v = potential(ns_pot);
  double s = 0.0;
  for (std::size_t i = 0; i < v.size(); ++i) s += v[i] * ns[i];
  return nspin_ == 1 ? 2.0 * s : s;
}

template void HubbardU::occupations<double>(const c64*, const double*, int, std::vector<double>&) const;
template void HubbardU::occupations<float>(const c32*, const double*, int, std::vector<double>&) const;

}  // namespace ldft
