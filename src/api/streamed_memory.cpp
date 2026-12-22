#include "api/streamed_memory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "api/system.hpp"
#include "core/error.hpp"
#include "numerics/dense_batched.hpp"
#include "solvers/streamed_chefsi.hpp"

namespace ldft {
namespace {

// Products such as (history * ng * nspin * sizeof(c64)) and the sum of individually
// representable allocations must not wrap on the way to a reservation.
using Count = __int128;
int64_t bytes(Count n) {
  LDFT_REQUIRE(n >= 0 && n <= std::numeric_limits<int64_t>::max(), "streamed memory size overflow");
  return static_cast<int64_t>(n);
}

struct Projectors {
  int total = 0, capacity = 0;
  Count storage = 0, blocks = 0;
};

Projectors projector_set(const ldft_streamed_shape& d, const int* atoms, const int* per_species, int spins) {
  std::array<bool, kMaxSpecies> used{};
  std::vector<int> counts(d.natoms);
  Count total = 0, shapes = 0, largest = 0;
  for (int a = 0; a < d.natoms; ++a) {
    const int s = atoms[a];
    LDFT_REQUIRE(s >= 0 && s < d.nspecies, "invalid atom species for streamed memory");
    const int n = per_species[s];
    LDFT_REQUIRE(n >= 0, "negative projector count");
    if (!used[s]) shapes += n;
    used[s] = true;
    counts[a] = n;
    total += n;
    largest = std::max<Count>(largest, n);
  }
  if (!total) return {};
  LDFT_REQUIRE(total <= std::numeric_limits<int>::max(), "too many projectors");
  const int capacity = NonlocalProjectors::tile_capacity(counts, d.projector_tile);
  // One phased complex tile and real position-independent factors for the distinct species.
  const Count tables = (Count(16) * capacity + 8 * shapes) * d.npw_pad;
  const Count blocks = d.natoms * largest * largest;
  const Count metadata = 4 * (6 * total + Count(2) * d.natoms + shapes);
  return {static_cast<int>(total), capacity, tables + 8 * spins * blocks + metadata, blocks};
}

ldft_streamed_plan reserve(const ldft_streamed_shape& d, const int* atoms, const int* projectors,
                           const int* hubbard, int nops, Count radial_tables) {
  LDFT_REQUIRE(d.npw_pad > 0 && d.ng > 0 && d.nbands > 0 && d.nbands <= d.npw_pad && d.nk > 0 &&
                   (d.nspin == 1 || d.nspin == 2), "invalid streamed basis, band, spin or k-point dimensions");
  LDFT_REQUIRE(d.fft1 > 0 && d.fft2 > 0 && d.fft3 > 0 && d.fft_batch > 0, "invalid streamed FFT dimensions");
  LDFT_REQUIRE(d.natoms > 0 && d.nspecies > 0 && d.nspecies <= kMaxSpecies, "invalid atom or species count");
  LDFT_REQUIRE(d.band_tile > 0 && d.projector_tile > 0 && d.mix_history > 0,
               "streamed band_tile, projector_tile and mix_history must be positive");
  const Count n = Count(d.fft1) * d.fft2 * d.fft3, ng = d.ng, pw = d.npw_pad, nb = d.nbands;
  LDFT_REQUIRE(ng <= n && n <= std::numeric_limits<int>::max(), "invalid FFT size for the density sphere");
  const Count spin = d.nspin, k = d.nk, nat = d.natoms, tile = std::min(d.band_tile, d.nbands);
  const auto beta = projector_set(d, atoms, projectors, 1);
  const auto hub = projector_set(d, atoms, hubbard, d.nspin);
  const Count width = std::max(beta.capacity, hub.capacity);
  // The solver can shorten panels internally, but the force, residual and projector
  // GEMMs use their full active widths. Only offsets *between* panels may exceed 2 GiB.
  LDFT_REQUIRE(16 * pw * std::max(tile, width) <= std::numeric_limits<int>::max(),
               "streamed: band_tile or projector_tile exceeds the BLAS panel limit; reduce tile sizes");
  ldft_streamed_plan p{};
  p.shape = d;
  p.ngpu = 1;
  p.gpu = -1;
  p.nproj = beta.total;
  p.nproj_hubbard = hub.total;
  p.projector_capacity = beta.capacity;
  p.hubbard_capacity = hub.capacity;
  p.orbital_bytes = bytes(16 * pw * nb);
  p.host_orbital_bytes = bytes(k * spin * p.orbital_bytes);
  p.projector_bytes = bytes(beta.storage + hub.storage);
  // PwBasis::upload stores all local k-point indices, vectors and kinetic energies, not just
  // the active channel. Symmetry may need the group sum or the orbit representation, plus XC maps.
  const Count sym = nops > 1 ? std::max(4 * n + 12 * ng + Count(60) * nops, 24 * ng + 4) + 16 * n : 0;
  p.basis_bytes = bytes(36 * (k * pw + ng) + 28 * nat + radial_tables + sym);

  // Fft3d shares the largest plan's work area (budget a complex grid per transform;
  // actual library work is backend- and factorisation-dependent). WaveFft holds at
  // least two boxes; RhoGrid holds three full or half boxes and the Hermitian maps.
  const Count wave = 16 * n * std::max(2, d.fft_batch);
  const Count work = 16 * n * std::max(3, d.fft_batch);
  const Count rho = d.rho_real_fft ? 48 * (n / d.fft3) * (d.fft3 / 2 + 1) + 8 * ng : 48 * n;
  p.fft_bytes = bytes(wave + work + rho);
  // IonicFields (including both core-tau arrays), 2D kernels and plane buffers, Hamiltonian,
  // rho in/out, Veff, geometry history, weights, LDOS, dielectric and channel accumulation.
  const Count ionic = 64 * ng + 16 * n + 16 * ng + Count(32) * d.fft3;
  const Count scf = (3 + ScfDriver::kHistory) * spin + 1 + 2 + spin + 1 + 1;
  p.fields_bytes = bytes(ionic + 8 * scf * n + 16 * k * spin * nb);
  // Mixer hist_x/hist_r, last_x/last_r/res and SCF x_in/x_out; optional FCC mask.
  p.mixer_bytes = bytes((Count(2) * d.mix_history + 5) * 16 * spin * ng + ng);

  // Only X survives the eigensolver. Its own bound includes the reduced dense solve,
  // orthogonalisation/rotation and the Chebyshev panels. Account separately for the
  // H application and final residual, without counting X a second time.
  const Count solver = StreamedChefsi::arena_bytes(d.npw_pad, d.nbands, d.band_tile);
#if defined(LDFT_HIP)
  // rocSOLVER obtains workspace through its handle, not the arena. Show the conventional
  // planning allowance separately; only the backend can determine the actual pool size.
  p.external_dense_allowance_bytes = bytes(heev_workspace_bound(d.nbands, 1));
#endif
  const Count apply = 16 * n + 32 * tile * width;
  const Count residual = 16 * (pw * tile + nb * nb) + 8 * (spin * n + nb);
  const Count occupation = 16 * (hub.capacity * tile + hub.blocks);
  const Count density = 8 * n * std::min(7, d.fft_batch - 1) + 8 * (nb + d.fft_batch);
  p.solver_bytes = bytes(std::max({solver - p.orbital_bytes + apply, residual + apply, occupation, density}));
  // PBE: total density, gradients, flux and divergence, optional orbit derivatives,
  // plus the simultaneous electrostatic and XC fields and possible odd-grid alignment.
  const Count alignment = d.rho_real_fft && n % 2 ? 24 * n : 0;
  const Count xc = 8 * n * (7 * spin + 1 + (nops > 1 ? 7 : 0)) + 32 * ng + alignment;
  p.potential_bytes = bytes(xc + 8 * n * (3 + spin) + 32 * ng);
  // LDOS/dielectric GMRES can be enabled at run time, regardless of the initial mixing
  // options. Include the whole restart cycle, RHS/output and two real-space buffers.
  p.screening_bytes = bytes(16 * ng * (kScreenKrylov + 6) + 16 * n + alignment);
  const Count derivative = 16 * width * (pw + 2 * tile) + 24 * (Count(beta.total) + hub.total) + 1536 * width;
  const Count common = 16 * ng * (3 + 2 * d.nspecies) + 48 * nat * 65;
  const Count core = 48 * ng + 8 * n * (1 + spin) + xc;
  p.force_bytes = bytes(std::max({derivative, common, core}));
  p.scratch_bytes = std::max({p.solver_bytes, p.potential_bytes, p.screening_bytes, p.force_bytes});
  const Count subtotal = Count(p.orbital_bytes) + p.basis_bytes + p.fft_bytes + p.fields_bytes +
                         p.projector_bytes + p.mixer_bytes + p.scratch_bytes;
  // Same allowance as the resident System for calibration, backend work areas, small
  // tables, reductions and alignment. Not a bound on allocations outside the arena.
  p.guard_bytes = bytes(subtotal / 5 + (96u << 20));
  p.arena_bytes = p.requested_arena_bytes = bytes(subtotal + p.guard_bytes);
  return p;
}

}  // namespace

ldft_streamed_plan streamed_memory_plan(const ldft_streamed_shape& d, const int* atoms,
                                        const int* projectors, const int* hubbard) {
  return reserve(d, atoms, projectors, hubbard, 0, 0);
}

ldft_streamed_plan streamed_memory_plan(const System& s) {
  const auto& b = *s.basis;
  const auto& opt = s.params;
  const auto& fft = b.fft_dims();
  const ldft_streamed_shape d{b.npw_pad(), b.ng(), fft[0], fft[1], fft[2], s.nbands, opt.nspin, b.nk(),
                              opt.scf.mixer.history, opt.band_tile, opt.projector_tile, s.fft_batch(),
                              opt.rho_real_fft, s.natoms(), static_cast<int>(s.species.size())};
  LDFT_REQUIRE(d.nspecies <= kMaxSpecies, "too many species for streamed memory");
  std::array<int, kMaxSpecies> projectors{}, hubbard{};
  // Four density tables per species; beta and pseudo-atomic radial functions use
  // the wave cutoff. Match FormFactors' padding without constructing the tables.
  const auto nodes = [](double cutoff) { return static_cast<Count>(std::ceil(1.1 * std::sqrt(2 * cutoff) / .01)) + 8; };
  Count tables = d.nspecies * (32 * nodes(b.ecut_rho()) + sizeof(SpeciesView));
  const Count table = 8 * nodes(b.ecut()) + sizeof(BetaView);
  for (int i = 0; i < d.nspecies; ++i) {
    const auto& sp = s.species[i];
    projectors[i] = sp.nproj();
    tables += (sp.nbeta() + sp.wfcs.size()) * table;
    if (!s.hubbard_shell_index.empty() && s.hubbard_shell_index[i] >= 0)
      hubbard[i] = 2 * sp.wfcs[s.hubbard_shell_index[i]].l + 1;
  }
  auto p = reserve(d, s.atom_species.data(), projectors.data(), hubbard.data(), s.symmetry.nops(), tables);
  if (opt.arena_mb > 0.0) {
    const double request = opt.arena_mb * 1048576.0;
    LDFT_REQUIRE(request < static_cast<double>(std::numeric_limits<int64_t>::max()), "arena_mb overflow");
    p.requested_arena_bytes = static_cast<int64_t>(request);
  }
  return p;
}

}  // namespace ldft
