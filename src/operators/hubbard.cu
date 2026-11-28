#include "operators/hubbard.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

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
                   bool with_single)
    : dev_(dev),
      basis_(basis),
      nspin_(nspin),
      natoms_(atoms.natoms()),
      proj_(dev, basis, tables.d_wfcs(), hubbard_channels(tables, species, shell), atoms, nspin, with_single) {
  LDFT_REQUIRE(u.size() == species.size(), "one Hubbard U per species");
  for (int a = 0; a < natoms_; ++a) {
    const int s = atoms.species()[a];
    species_of_atom_.push_back(s);
    u_atom_.push_back(shell[s] >= 0 ? u[s] : 0.0);
    occ_atom_.push_back(shell[s] >= 0 ? species[s].wfcs[shell[s]].occupation : 0.0);
  }
  LDFT_REQUIRE(proj_.nproj() > 0, "DFT+U: no atom carries a Hubbard shell");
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
    gemm_batched(dev_, 'C', 'N', nproj, nband, npw, Cplx<R>{1, 0}, table, npw, proj_.table_stride(), psi + s * nk * sx,
                 npw, sx, Cplx<R>{0, 0}, p + s * nk * sp, nproj, sp, nk);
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
