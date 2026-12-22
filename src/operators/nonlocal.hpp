// Layer 3 (operators): the non-local projectors and their coupling matrices.
//
// A projector function is (atom a, beta b of its species, m): in reciprocal space
//   B_k[G, p] = 4 pi / sqrt(Omega) (-i)^l beta_b(|k+G|) Y_lm(k+G) exp(-i (k+G).r_a).
// The non-local operator is V_nl = sum_a sum_ij |B_ai> D^a_ij <B_aj|; with an overlap (PAW, ultrasoft)
// S = 1 + sum_a sum_ij |B_ai> Q^a_ij <B_aj|. Norm-conserving potentials are the case without Q, where
// D^a couples betas of equal (l, m) only.
//
// Layout: the table is [nk][nproj][npw_pad] (a column-major npw_pad x nproj matrix per k-point), so
// P = B^H psi and B (D P) are strided batched GEMMs against wavefunctions [nks][nband][npw_pad].
// Coupling matrices are dense per-atom blocks D[nspin_d][natoms][nmax][nmax].
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/pw_basis.hpp"
#include "crystal/species.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

// One radial function of a species and its angular momentum: an entry of a BetaView array.
struct ProjectorChannel {
  int table;
  int l;
};

class NonlocalProjectors {
 public:
  // The pseudopotential's projectors with their coupling matrices.
  // with_single: also keep the table rounded to single precision (for single-precision wavefunctions)
  // projector_tile: zero keeps the full table. Positive is a hard column limit, one k-point, full sphere,
  // norm-conserving and double precision only. Both constructors take it.
  NonlocalProjectors(Device& dev, const PwBasis& basis, const SpeciesTables& tables,
                     const std::vector<Species>& species, const AtomList& atoms, bool with_single = false,
                     int nspin_d = 1, int projector_tile = 0);
  // A projector set over any radial functions: channels[s] lists those of species s as entries of `views`
  // (device array). The coupling matrices start at zero, one block per spin (nspin_d) and atom; see
  // set_dmat. Used for the Hubbard shells of DFT+U.
  NonlocalProjectors(Device& dev, const PwBasis& basis, const BetaView* views,
                     const std::vector<std::vector<ProjectorChannel>>& channels, const AtomList& atoms, int nspin_d,
                     bool with_single = false, int projector_tile = 0);

  // Whole atoms in input order: D never couples different tiles. A resident set has a single tile.
  struct Tile {
    int first, count;  // global projector offset, number of columns
  };
  static int tile_capacity(const std::vector<int>& atom_counts, int projector_tile);
  int tile_capacity() const { return tile_capacity_; }
  bool tiled() const { return tiled_; }
  const std::vector<Tile>& tiles() const { return tiles_; }
  // One k-point. The returned [tile.count][npw_pad] table is valid until a different tile, update or
  // rebuild. Consumers run on the owning stream. No full d_table() / table<R>() exists when tiled.
  const c64* tile_table(const Tile& tile) const;
  // One spin. Project psi[nband][npw_pad] into p[nband][tile.count], optionally also dp = D p;
  // return the same table as tile_table() for the back product or force contraction.
  const c64* project_tile(const Tile& tile, const c64* psi, c64* p, c64* dp, int nband, int spin) const;
  void apply_d_tile(const Tile& tile, const c64* p, c64* dp, int nband, int spin) const;

  // Rebuild the table for the atoms' current positions: the columns of the atoms that moved since the last
  // update (all of them after rebuild or assign_table, or for a dressed set); nothing if none moved.
  void update(const AtomList& atoms);
  // Channels (packed frames, System::label_packed): the table holds [nchan][nk][nproj][npw_pad], one block of
  // k-points per frame of the same atoms, written by update_channels from the frames' positions. A
  // Hamiltonian with nchan spin channels then applies channel c's projectors to its channel c (one strided
  // batched product over all of them). Norm-conserving sets; set at set-up (persistent arena memory).
  void set_channels(int nchan);
  int channels() const { return channels_; }
  void update_channels(const std::vector<const AtomList*>& frames);
  // updates that wrote columns, and the atoms' columns they wrote (tests)
  i64 updates() const { return updates_; }
  i64 moved_columns() const { return moved_columns_; }
  // The basis now holds other k-points (a moved window, PwBasis::move_window): the position-independent
  // factors again, then the table.
  void rebuild(const AtomList& atoms);
  // Replace the table by another one of the same layout [nk][nproj][npw_pad] (device), in both precisions:
  // the orthogonalised Hubbard projectors (OrthoAtomic). update() would rebuild it from the radial functions.
  void assign_table(const c64* table);

  int nproj() const { return nproj_; }
  int nmax() const { return nmax_; }          // largest number of projectors on one atom
  const PwBasis& basis() const { return basis_; }  // the wavefunctions' (the half sphere for real ones)
  // Ultrasoft data sets: S = 1 + B q B^H with the matrices q[natoms][nmax][nmax] (set_qmat; all zero or
  // never set: S = 1).
  bool has_overlap() const { return d_qmat_ != nullptr; }
  void set_qmat(const std::vector<double>& qmat);
  const std::vector<double>& qmat() const { return qmat_host_; }  // host copy (empty without an overlap)
  // Bumped whenever the table or q changes (update, assign_table, set_qmat): caches built from them
  // (the Woodbury inverse of S, Hamiltonian::apply_s_inv) compare it.
  unsigned long long version() const { return version_; }
  // qp[w][p] = sum_j q^a_ij p[w][off_a + j]
  template <class R>
  void apply_q(const Cplx<R>* p, Cplx<R>* qp, i64 nvec, int nband) const;
  const c64* d_table() const { return d_table_; }  // [nk][nproj][npw_pad]
  // the table in precision R (the single-precision copy exists only if asked for at construction)
  template <class R>
  const Cplx<R>* table() const;
  i64 table_stride() const { return static_cast<i64>(nproj_) * npw_pad_; }

  // dp[w][p] = sum_j D^a_ij p[w][off_a + j] for nvec coefficient vectors of length nproj
  // (w runs over [nks][nband] flattened; spin of w = (w / nband) / nk selects the spin block of D).
  template <class R>
  void apply_d(const Cplx<R>* p, Cplx<R>* dp, i64 nvec, int nband) const;

  // Strain derivatives of the table contracted with y[nspin][nk][nproj][npw_pad] (the stress contracts them
  // with the bands' adjoint): out6[c] = 2 Re sum conj(y) d B / d eps_ab over spins, k-points, projectors and
  // plane waves, for the six symmetric strains (xx, yy, zz, yz, xz, xy), where
  //   d B / d eps_ab = -1/2 delta_ab B - 1/2 (q_b d/dq_a + q_a d/dq_b) of the radial-angular factor, times
  // the phase. Every projector-plane-wave pair evaluates its radial table, harmonics and phase once for
  // the six (fourth external review, 28 Nov 2026: a third of the stress of 64 atoms).
  void contract_strain(const AtomList& atoms, const c64* y, int nspin, double* out6) const;
  // The gradient of the projectors' shapes with the wave vector p = k + G, times the same phases exp(-i p.r_a):
  // out[a][ik][proj][g] = 4 pi / sqrt(Omega) (-i)^l d/dp_a [beta_l(p) Y_lm(p)] exp(-i p.r_a)
  // (a = x, y, z), complex full sphere only. The velocity operator of NMR takes d/dp + d/dp' of B(p) D B(p')^H,
  // where the phases' derivatives cancel.
  void gradient_table(const AtomList& atoms, c64* out) const;

  // DFT+U with an overlap operator (ultrasoft and PAW data sets): the projectors become
  //   S phi = phi + B q B^H phi
  // with the pseudopotential's set B on the same basis (Quantum ESPRESSO's "atomic" Hubbard projectors),
  // now and after every update(), which must follow that of B. table() and d_table() then hold S phi in
  // both precisions; d_plain_table() keeps phi, and d_bphi() = B^H phi [nk][nproj][nproj of B] (a
  // column-major nproj(B) x nproj matrix per k-point), for the derivatives. Null undoes nothing.
  void dress_with_overlap(const NonlocalProjectors* beta);
  const NonlocalProjectors* overlap_set() const { return dress_; }
  const c64* d_plain_table() const { return d_plain_ ? d_plain_ : d_table_; }
  const c64* d_bphi() const { return d_bphi_; }

  const std::vector<int>& proj_atom() const { return proj_atom_; }
  const double* d_dmat() const { return d_dmat_; }
  int nspin_d() const { return nspin_d_; }
  const i32* d_atom_offset() const { return d_atom_off_; }
  const i32* d_proj_atom_list() const { return d_proj_atom_; }    // [nproj]: atom of each projector
  const i32* d_proj_local_list() const { return d_proj_local_; }  // [nproj]: index within its atom
  const i32* d_atom_count() const { return d_atom_n_; }
  int natoms() const { return natoms_; }
  // first projector and number of projectors of every atom
  const std::vector<int>& atom_offset() const { return atom_off_; }
  const std::vector<int>& atom_count() const { return atom_n_; }
  // Replace the coupling matrices: dmat[nspin_d][natoms][nmax][nmax].
  void set_dmat(const std::vector<double>& dmat);
  // (internal, public for the device lambda) table[ik][p][g] of the atoms at cart (device, [natoms][3]);
  // sel: only these nat atoms (null: all)
  void write_columns(const double* cart, c64* table, c32* t32, const i32* sel, int nat);
  // (internal, public for the device lambda) the shapes from the first projector of each
  void compute_shapes(const i32* first);

 private:
  void init(const std::vector<std::vector<ProjectorChannel>>& channels, const AtomList& atoms,
            const std::vector<double>* dmat, bool with_single, int projector_tile);
  void dress_table();  // d_table_ (phi) -> S phi, keeping phi in d_plain_

  Device& dev_;
  const PwBasis& basis_;
  const BetaView* views_;
  int nproj_ = 0, nmax_ = 0, npw_pad_ = 0, natoms_ = 0, nspin_d_ = 1;
  std::vector<int> proj_atom_, atom_off_, atom_n_;
  // device: per projector (atom, global beta, l, lm index, index within its atom), per atom offset
  i32* d_proj_atom_ = nullptr;
  i32* d_proj_beta_ = nullptr;
  i32* d_proj_l_ = nullptr;
  i32* d_proj_lm_ = nullptr;
  i32* d_proj_local_ = nullptr;
  i32* d_atom_off_ = nullptr;
  i32* d_atom_n_ = nullptr;
  double* d_dmat_ = nullptr;  // [nspin_d][natoms][nmax][nmax]
  double* d_qmat_ = nullptr;  // [natoms][nmax][nmax], null without an overlap
  std::vector<double> qmat_host_;
  unsigned long long version_ = 1;
  c64* d_table_ = nullptr;
  c32* d_table32_ = nullptr;
  bool tiled_ = false;
  int tile_capacity_ = 0;
  std::vector<Tile> tiles_;
  c64* d_tile_ = nullptr;
  mutable int loaded_first_ = -1;
  const double* d_cart_ = nullptr;  // positions of the current AtomList (tiled)
  double* d_amplitude_ = nullptr;   // tiled: signed real or imaginary component of each shape
  // the position-independent factor of the projectors of one (radial table, lm) pair:
  // [nk][nshape][npw_pad], and the pair of every projector [nproj]
  int nshape_ = 0;
  c64* d_shape_ = nullptr;
  i32* d_proj_shape_ = nullptr;
  i32* d_shape_first_ = nullptr;  // [nshape]: a projector of each
  const NonlocalProjectors* dress_ = nullptr;  // the set whose overlap dresses this one
  std::vector<Vec3> last_cart_;  // the positions of the last update (empty: the next one writes all columns)
  i32* d_moved_ = nullptr;       // [natoms]: the atoms whose columns an update rewrites
  i64 updates_ = 0, moved_columns_ = 0;
  int channels_ = 1;
  c64* d_plain_ = nullptr;                     // [nk][nproj][npw_pad]: phi, when dressed
  c64* d_bphi_ = nullptr;                      // [nk][nproj][nproj of dress_]
};

template <>
inline const c64* NonlocalProjectors::table<double>() const {
  return d_table_;
}
template <>
inline const c32* NonlocalProjectors::table<float>() const {
  return d_table32_;
}

}  // namespace ldft
