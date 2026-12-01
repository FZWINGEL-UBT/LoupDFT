// Layer 3 (operators): the one-centre terms of the projector augmented-wave method (PAW).
//
// Inside each atom's augmentation sphere the all-electron density is built from the partial waves phi_i,
// the plane-wave density there from the pseudo partial waves phi~_i plus the compensation charges Q_ij, and
// their difference enters through energies on the atom's radial mesh (Kresse and Joubert 1999). The
// discretisation is Quantum ESPRESSO's (7.5 and 7.6 alike, PW/src/paw_onecenter.f90), so the energies
// agree with that code to rounding:
//
//   E_PAW = sum_a ( E_H[n1] + E_xc[n1 + n_c] - E_H[n~1] - E_xc[n~1 + n~_c] )
//   n1(r)  = sum_ij B_ij phi_i(r) phi_j(r)                    (B: the atom's becsum, sum_n f_n <psi|p_i><p_j|psi>)
//   n~1(r) = sum_ij B_ij (phi~_i(r) phi~_j(r) + Q_ij(r))      (the pseudo density with its compensation charge)
//
// with the all-electron core n_c and the pseudo core n~_c (PP_AE_NLCC, PP_NLCC). Its derivative
// D1_ij = dE_PAW / dB_ij joins the screened D of the ultrasoft part (D0 + int V_eff Q_ij): the Hamiltonian,
// the forces and the stress need nothing else.
//
// The densities are expanded in real spherical harmonics up to L = 2 l_max of the projectors on the radial
// mesh. Hartree potentials are Numerov solutions on the logarithmic mesh (QE's radial_grids::hartree);
// exchange and correlation are evaluated on a product grid of directions (Gauss-Legendre in cos theta, equal
// steps in phi) that integrates products of three harmonics of the densities' degree exactly (two degrees
// more for GGA gradients), with the gradient's angular parts from the harmonics' derivatives. Integrals are
// QE's Simpson rule: energies over the whole mesh, D over the projectors' range (kkbeta).
//
// becsum and D arrays use Augmentation's layout [nspin][natoms][nmax][nmax], real and symmetric (both
// triangles hold B_ij; QE's packed becsum counts off-diagonal pairs twice, which is the same sum).
//
// Meta-GGAs (r2SCAN; on the host only): both parts also carry a kinetic energy density,
//   tau1(r) = 1/2 sum_ij B_ij grad(phi_i Y_i) . grad(phi_j Y_j) + tau_c,
// whose harmonics follow from the Gaunt coefficients with grad_O Y_i . grad_O Y_j projected onto Y_LM as
// kappa = (l_i (l_i + 1) + l_j (l_j + 1) - L (L + 1)) / 2 times the coefficient (r^2 included):
//   tau_LM = 1/2 sum_ij B_ij c(LM; i, j) (r^2 R_i' R_j' + kappa R_i R_j),  R = phi / r,
// and D1 gains 1/2 c(LM; i, j) int (r^2 R_i' R_j' + kappa R_i R_j) v_tau,LM. The cores' tau: the
// all-electron core's from the data set's core orbitals where it has them (else its von Weizsaecker form),
// the pseudo core's von Weizsaecker form, the same function the plane-wave grid adds (FormFactors).
// The compensation charges carry no tau.
// Not built: non-collinear spins. Spin-polarised cells use the polarised functional on
// (n_up + n_c / 2, n_dn + n_c / 2) (and tau_s + tau_c / 2).
//
// Exchange and correlation are nearly all of the work: the functional at some 10^5 points per atom and part.
// Beyond the pair and augmentation functions' range both parts are their cores alone, so those points' energy
// is a constant of the species, computed once (SpeciesData::xc_end). After set_device the points are
// evaluated on the device for all atoms at once (PawXcDevice), where its double precision is slow some of
// them on the host's threads at the same time; densities, Hartree terms and the D integrals stay on the host.
#pragma once
#include <memory>
#include <vector>

#include "crystal/atom_list.hpp"
#include "crystal/lattice.hpp"
#include "crystal/species.hpp"
#include "crystal/symmetry.hpp"

namespace ldft {

class Device;
class PawXcDevice;

struct PawEnergy {
  double total = 0.0;  // E_PAW, Ha
  // sums over the atoms: total = hartree_ae + xc_ae - hartree_ps - xc_ps
  double hartree_ae = 0.0, hartree_ps = 0.0, xc_ae = 0.0, xc_ps = 0.0;
};

class PawOneCentre {
 public:
  // xc: the functional's XcId. nmax: the becsum block size (Augmentation::nmax()). core_tau (meta-GGAs):
  // the cores' tau in the one-centre terms, as mgga_core_tau puts the pseudo core's on the grid (the two
  // must agree: with the grid's off and the spheres' on, r2SCAN on PAW Si2 diverged; 1 Dec 2026).
  PawOneCentre(const std::vector<Species>& species, const AtomList& atoms, int nmax, int nspin, int xc,
               bool core_tau = true);
  ~PawOneCentre();

  // Exchange and correlation on this device from now on (nullptr: on the host). Its tables are persistent
  // buffers of the device's arena: call once, at set-up. share: the fraction of the atoms (of each species
  // and part) whose points the device evaluates while the host's threads take the others at the same time;
  // negative: all on devices with fast double precision (fp64_ratio <= 4), else split by a cost model
  // (evaluate_device; RTX 4000 Ada with 36 host threads: the device's points of Si64 took 1.64 s and the
  // host's 2.1 s). The split is fixed by the data, the share and the thread count, so results repeat; host
  // and device points agree to some 1e-14 relative.
  void set_device(Device* dev, double share = -1.0);
  bool on_device() const { return gpu_ != nullptr; }
  // evaluate(..., single = true) in single precision on the device: mode 0 never, 1 where its double
  // precision is slow (fp64_ratio > 4; the default), 2 on any device. single_ok(): the mode applies here.
  void set_single(int mode) { single_mode_ = mode; }
  bool single_ok() const { return gpu_ && (single_mode_ >= 2 || (single_mode_ == 1 && slow_fp64_)); }
  double device_share() const { return share_; }  // -1: the cost model's

  bool active() const { return active_; }  // some atom has PAW data
  int nmax() const { return nmax_; }
  std::size_t size() const { return static_cast<std::size_t>(nspin_) * natoms_ * nmax_ * nmax_; }

  // E_PAW of these becsums; with d, also D1 = dE_PAW / dB (zero for atoms without PAW data). D1 is QE's:
  // exact for LDA (1e-9 of the central differences of E, JTH Si), not quite for GGA, whose potential
  // takes the divergence of the gradient term after projecting it onto the harmonics up to lmax_rho + 2
  // (5e-6 of D at the free atoms' becsum, more for strongly anisotropic ones).
  // single: the device evaluates exchange and correlation in single precision, all parts on it (for the SCF
  // steps whose wavefunctions are single-precision: some 1e-6 of E_xc and D1, against the device's slow double
  // precision); ignored on the host and on devices with fast double precision.
  PawEnergy evaluate(const std::vector<double>& bec, std::vector<double>* d, bool single = false) const;
  // The free atoms' becsum: occupations of the partial waves (PP_OCCUPATIONS) spread evenly over m, on the
  // diagonal (QE's PAW_atomic_becsum without its noise); with nspin = 2 split by the species' starting
  // magnetisation (1 + m) / 2 and (1 - m) / 2.
  std::vector<double> starting_becsum(const std::vector<double>& start_mag) const;

  // The operations to symmetrise becsums and D with: B_image(a) = (1/N) sum_s R_s B_a R_s^T with R_s the
  // block-diagonal rotation of the atom's projector harmonics (as HubbardU's occupations). Without this
  // call, none.
  void set_symmetry(const Symmetry& sym, const Lattice& lat);
  void symmetrize(std::vector<double>& m) const;

  // sum over spins and atoms of sum_ij a_ij b_ij (e.g. D1 . B, the one-centre part of the band energy)
  double dot(const std::vector<double>& a, const std::vector<double>& b) const;

  // Per species: the radial and angular data (public for the test hooks).
  struct Term {
    int i, j, nmb, LM;  // projector pair i <= j, its beta pair, the density's harmonic
    double ap;          // Gaunt coefficient int Y_LM Y_lm(i) Y_lm(j)
    double kap;         // (l_i (l_i + 1) + l_j (l_j + 1) - L (L + 1)) / 2 (meta-GGA tau)
  };
  struct SpeciesData {
    bool paw = false;
    int mesh = 0, kkbeta = 0, nbeta = 0, nh = 0, lmax_rho = 0, l1 = 0, l2 = 0, nx = 0;
    // From xc_end on, both parts' valence densities and those of their neighbours (the radial stencil) vanish
    // (the pair and augmentation functions end at iraug): the points there see the cores alone, so their
    // exchange-correlation energies are constants (tail_ae, tail_ps), and D1 integrates below kkbeta <
    // xc_end. Points evaluated per part: [0, xc_end) (JTH Si and Fe: 1933 and 1953 of 2342).
    int xc_end = 0;
    double tail_ae = 0.0, tail_ps = 0.0;
    double dx = 0.0;
    std::vector<double> r, rab, r2, sqr, sw_mesh, sw_kk;  // mesh; Simpson weights over the mesh and kkbeta
    std::vector<int> proj_beta, proj_l, proj_lm;           // [nh]
    std::vector<double> proj_occ;                          // [nh]: the starting becsum's diagonal
    std::vector<double> pfunc, ptfunc;                     // [nbp][mesh]: phi_n phi_m, phi~_n phi~_m (r^2 included)
    std::vector<double> qfunc;                             // [nbp][lmax_rho + 1][mesh]: r^2 Q^L_nm
    std::vector<double> core_ae, core_ps;                  // [mesh]
    // meta-GGAs: r^2 R_n' R_m' and R_n R_m of both parts [nbp][mesh] (zero beyond the augmentation's
    // cutoff), the cores' tau [mesh]
    std::vector<double> kfunc, ktfunc, rfunc, rtfunc, core_tau_ae, core_tau_ps;
    std::vector<double> ww, cos_th, sin_th;                // [nx]
    std::vector<double> ylm, dylmt, dylmp;                 // [nx][l2]
    std::vector<Term> terms;
  };
  const SpeciesData& species_data(int s) const { return data_[s]; }

 private:
  PawEnergy atom_terms(int a, const std::vector<double>& bec, std::vector<double>* d) const;  // one atom's part
  PawEnergy evaluate_device(const std::vector<double>& bec, std::vector<double>* d, bool single) const;
  // the atom's becsum packed as QE's (off-diagonal pairs twice) [nspin][nh][nh]
  void pack_becsum(int a, const std::vector<double>& bec, std::vector<double>& bp) const;
  // one part's (all-electron or pseudo) density harmonics, added to rho [nspin][l1][mesh] (r^2 included,
  // without the core)
  void part_density(const SpeciesData& P, const double* bpack, bool ae, double* rho) const;
  // its Hartree energy and potential's harmonics vh [l1][mesh]
  double part_hartree(const SpeciesData& P, const double* rho, std::vector<double>& vh) const;
  // the XC energy of one part (the tail's constant included); with want_v also its potential's harmonics
  // (vxc) on the D1 window [0, kkbeta), zero beyond
  // (meta-GGAs: tau_lm [nspin][l1][mesh] (r^2 included, without the core) and its potential's harmonics vtau)
  double xc_part(const SpeciesData& P, bool ae, const std::vector<double>& rho_lm, std::vector<double>& vxc,
                 bool want_v, const double* tau_lm = nullptr, std::vector<double>* vtau = nullptr) const;
  // one part's kinetic energy density harmonics, added to tau [nspin][l1][mesh] (r^2 included, without the core)
  void part_tau(const SpeciesData& P, const double* bpack, bool ae, double* tau) const;
  // D1's meta-GGA term of one part: sgn 1/2 c int (r^2 R_i' R_j' + kappa R_i R_j) v_tau,LM
  void add_d1_tau(int a, const SpeciesData& P, bool ae, const double* vtau, std::vector<double>& d) const;
  // the XC energy of the points [kbeg, kend) of one part; with want_v the potential, valid below kend - 1
  double xc_points(const SpeciesData& P, const double* rho_lm, const std::vector<double>& core,
                   std::vector<double>& vxc, bool want_v, int kbeg, int kend, const double* tau_lm = nullptr,
                   const std::vector<double>* core_tau = nullptr, std::vector<double>* vtau = nullptr) const;
  // its work on [kbeg, kend) in blocks of 64 points from kbeg: eix[ix] += the points' weighted energies per
  // direction; with want_v added to vxc the potential's harmonics there without the divergence's radial
  // part, and (GGA) to h0 and divs h's radial harmonics and the angular divergence ([nspin][l1][mesh] each).
  // Ranges that start on block boundaries give the whole range's vxc, h0 and divs bit for bit.
  // (meta-GGAs: tau_lm and core_tau in, the harmonics of v_tau added to vtau)
  void xc_range(const SpeciesData& P, const double* rho_lm, const std::vector<double>& core, bool want_v,
                int kbeg, int kend, double* eix, double* vxc, double* h0, double* divs,
                const double* tau_lm = nullptr, const double* core_tau = nullptr, double* vtau = nullptr) const;
  // vxc -= divs / r^3 + (d h0 / dr) / r^2: the divergence's radial part, on the whole mesh
  void xc_divergence(const SpeciesData& P, double* vxc, const double* h0, const double* divs) const;
  // D1 of one part added to the atom's block of d: sgn int (p_ij [+ Q_ij]) (vxc + vh)
  void add_d1(int a, const SpeciesData& P, bool ae, const double* vxc, const double* vh, std::vector<double>& d) const;

  int nspin_, natoms_, nmax_, xc_, xc_lda_;
  bool gga_ = false, mgga_ = false, active_ = false;
  std::vector<int> atom_species_;
  std::vector<SpeciesData> data_;
  // per operation: the atom map and, per atom, the block-diagonal rotation [nmax][nmax]
  std::vector<std::vector<int>> sym_image_;
  std::vector<std::vector<double>> sym_d_;
  std::unique_ptr<PawXcDevice> gpu_;
  // evaluate_device's parts in groups of one species and kind (all-electron or pseudo), with their radial
  // densities, potentials and Hartree potentials, kept from call to call: allocating and zeroing them (some
  // 120 MB for 64 Si atoms) took 9 ms a call on one thread
  struct Group {
    int sp;
    bool ae;
    std::vector<int> atoms;
    std::vector<double> rho, vxc, exc, eh;
    std::vector<std::vector<double>> vh;
  };
  mutable std::vector<Group> groups_;
  mutable std::vector<int> slot_ae_, slot_ps_;  // group * natoms + member
  mutable std::vector<double> host_scratch_;     // the host share's sums by direction, h0 and divs per part
  double share_ = 1.0;  // the device's fraction of each group's atoms (-1: by the cost model)
  int single_mode_ = 1;
  bool slow_fp64_ = false;  // the device's double precision is slow (fp64_ratio > 4)
};

}  // namespace ldft
