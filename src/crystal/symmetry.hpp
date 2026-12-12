// Layer 2 (crystal): space-group operations of a crystal and irreducible k-point meshes.
//
// An operation acts on fractional coordinates (columns) as x' = W x + t with an integer matrix W.
// In Cartesian coordinates r' = R r + tau with R = A^T W A^-T (A: lattice rows). Reciprocal fractional
// coordinates transform with W^-T. Operations are found by this class (no external library): the lattice
// point group from integer matrices that keep the metric, then the translations that map the atoms onto
// themselves.
#pragma once
#include <array>
#include <vector>

#include "core/mat3.hpp"
#include "crystal/lattice.hpp"

namespace ldft {

struct SymOp {
  int w[3][3];
  double t[3];
};

class Symmetry {
 public:
  // The identity only.
  Symmetry();
  // All operations of the crystal. tol: tolerance on positions, Bohr.
  static Symmetry find(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac,
                       double tol = 1e-5);
  // From given operations (e.g. spglib's); the atom map is rebuilt.
  static Symmetry from_ops(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac,
                           std::vector<SymOp> ops, double tol = 1e-5);

  // The operations that map the FFT grid n1 x n2 x n3 onto itself (rotation and translation). On the
  // grid the discretised energy is invariant under these only; an operation with a translation off the
  // grid would make "with symmetry" differ from "without" by the grid's egg-box error.
  Symmetry grid_compatible(const std::array<int, 3>& dims) const;

  // The operations that map the Monkhorst-Pack mesh k = (i + shift/2) / n onto itself (with k -> -k if
  // time_reversal). A sum over a mesh has only this symmetry: averaging its density, forces or stress over
  // operations outside the subgroup changes the result (review of 28 Nov 2026: 4e-5 Ha/atom and
  // 2.5e-4 Ha/Bohr^3 on Si2 with a 4x1x1 mesh).
  Symmetry mesh_compatible(const std::array<int, 3>& n, const std::array<int, 3>& shift, bool time_reversal) const;

  // The operations that leave a sawtooth dipole/external potential along `axis` (default z = 2) invariant
  // (Neugebauer & Scheffler, PRB 46, 16067, 1992; Bengtsson, PRB 59, 12301, 1999):
  // W[axis][j] == delta_{axis,j}, W[j][axis] == delta_{axis,j}, and t[axis] integer (tol 1e-6).
  // Preserves in-plane symmetry (e.g. C_3v on hexagonal (111) slabs) and always forms a closed subgroup.
  Symmetry dipole_compatible(int axis = 2) const;

  // The operations that leave the 2D truncated Coulomb kernel along `axis` (default z = 2) invariant
  // (Sohier, Calandra & Mauri, PRB 96, 075448, 2017): W[axis][j] == W[j][axis] == 0 for j != axis and
  // W[axis][axis] in {+1, -1} (any t[axis] allowed). Always forms a closed subgroup.
  Symmetry coulomb_2d_compatible(int axis = 2) const;

  // The same operations for other positions of the same atoms: the atom map is rebuilt. False, and
  // nothing changes, if one of the operations does not map those atoms onto themselves.
  bool remap(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac, double tol = 1e-5);

  int nops() const { return static_cast<int>(ops_.size()); }
  const SymOp& op(int s) const { return ops_[s]; }
  // image(s, a): the atom that operation s sends atom a to
  int image(int s, int a) const { return map_[s][a]; }
  // Cartesian rotation of operation s
  Mat3 rotation(const Lattice& lat, int s) const;
  // W^-T of operation s (integer): acts on reciprocal fractional coordinates and Miller indices
  std::array<std::array<int, 3>, 3> recip(int s) const;

  // F_a <- (1/N) sum_s R_s^T F_image(s, a);  sigma <- (1/N) sum_s R_s^T sigma R_s
  void symmetrize_forces(const Lattice& lat, std::vector<Vec3>& f) const;
  void symmetrize_tensor(const Lattice& lat, Mat3& m) const;

 private:
  std::vector<SymOp> ops_;
  std::vector<std::vector<int>> map_;
};

struct KMesh {
  std::vector<Vec3> k;     // fractional (reciprocal-lattice units)
  std::vector<double> w;   // weights, sum 1
};

// Monkhorst-Pack mesh k = (i + shift/2) / n. With `sym`, points related by an operation (W^-T) or, with
// time_reversal, by k -> -k are merged; operations that do not map the mesh onto itself are not used.
KMesh monkhorst_pack(const std::array<int, 3>& n, const std::array<int, 3>& shift, const Symmetry* sym,
                     bool time_reversal);

}  // namespace ldft
