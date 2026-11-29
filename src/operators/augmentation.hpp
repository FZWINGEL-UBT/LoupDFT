// Layer 3 (operators): the augmentation charges of ultrasoft data sets.
//
// The charge of a pair of projector functions i = (beta, m), j = (beta', m') of one atom is augmented by
//
//   Q_ij(r) = sum_LM c(LM; l m, l' m') Q^L_bb'(r) Y_LM(r),      (c: Gaunt coefficients of real harmonics)
//   Q_ij(G) = (4 pi / Omega) sum_LM (-i)^L c(LM; ...) Y_LM(G) int [r^2 Q^L_bb'(r)] j_L(G r) dr,
//
// tabulated once per species on the density sphere (without the atoms' phases). With them:
//
//   rho_s(G)  += sum_a exp(-i G.R_a) sum_ij becsum^{a,s}_ij Q_ij(G),
//                becsum_ij = sum_nk w_k f_nk Re[ <beta_i|psi>^* <beta_j|psi> ]
//   D^{a,s}_ij = D0_ij + int V_eff,s(r) Q_ij(r - R_a) d^3r = D0_ij + Omega sum_G Re[ V_s(G)^* Q_ij(G) exp(-i G.R_a) ]
//   q_ij       = int Q_ij d^3r                                  (the overlap S = 1 + sum |beta_i> q_ij <beta_j|)
//
// Matrices are [natoms][nmax][nmax] (per spin where the name says so), nmax the largest number of projector
// functions on one atom, in the order of NonlocalProjectors. Atoms of norm-conserving species have zero
// q and only D0.
//
// Q_ij(r) and the potentials are real, so Q_ij(-G) = conj Q_ij(G) and every sum over G above pairs G with
// -G into twice the real part: the tables hold half of the sphere (G = 0 and one of every pair +-G), the
// sums over G run over that half with weight 2 (1 at G = 0), and the augmentation density is written at
// -G as the conjugate. The screened D is then a real matrix product over the half (a quarter of the
// complex product's arithmetic over the whole sphere).
#pragma once
#include <vector>

#include "core/device.hpp"
#include "core/mat3.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/species.hpp"
#include "operators/nonlocal.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

class Augmentation {
 public:
  Augmentation(Device& dev, RhoGrid& grid, const SpeciesTables& tables, const std::vector<Species>& species,
               const AtomList& atoms, const NonlocalProjectors& nl, int nspin);

  int nmax() const { return nmax_; }
  int natoms() const { return natoms_; }
  int nspin() const { return nspin_; }
  std::size_t block() const { return static_cast<std::size_t>(natoms_) * nmax_ * nmax_; }
  const std::vector<double>& qmat() const { return qmat_; }  // [natoms][nmax][nmax]
  const std::vector<double>& d0() const { return d0_; }      // [natoms][nmax][nmax], Ha

  // bec[nspin][natoms][nmax][nmax] of the wavefunctions psi[nks][nband][npw_pad] with weights w_k f (device).
  template <class R>
  void becsum(const Cplx<R>* psi, const double* weight, int nband, std::vector<double>& bec) const;
  // rho[nspin][nfft] += the augmentation charge of bec.
  void add_density(const std::vector<double>& bec, double* rho);
  // dmat[nspin][natoms][nmax][nmax] = D0 + int veff Q for veff[nspin][nfft].
  void screened_d(const double* veff, std::vector<double>& dmat);
  // The force of the augmentation charges moving with their atoms in the potential veff[nspin][nfft]:
  //   F_a = -sum_s int V_s(r) sum_ij bec_ij dQ_ij(r - R_a)/dR_a d^3r
  //       = -Omega sum_s sum_G G Im[ conj(V_s(G)) sum_ij bec_ij Q_ij(G) exp(-i G.R_a) ]
  // added to f[natoms] (Ha/Bohr).
  void add_forces(const double* veff, const std::vector<double>& bec, std::vector<Vec3>& f);
  // The stress of the augmentation charges, whose shape follows the strain: with N(G) = Omega rho(G),
  //   sigma_ab -= (1 / Omega) sum_s sum_a sum_G Re[ conj(V_s(G)) exp(-i G.R_a) sum_ij bec_ij d(Omega Q_ij(G)) / d eps_ab ]
  // (the potential's coefficients and the atoms' phases held fixed; G follows the strain, G -> G - eps G).
  // The derivative of Y_LM(G) q^L(|G|) along the strain is a central difference in G of relative step 1e-4
  // (error 1e-8 of the term), which spares gradients of the harmonics up to L = 6. Added to out (Ha/Bohr^3).
  void add_stress(const double* veff, const std::vector<double>& bec, Mat3& out);
  // sum_ij bec_ij q_ij over atoms and spins: the electrons in the augmentation charges.
  double charge(const std::vector<double>& bec) const;
  // Q_ij(G) of one species from its terms (pair, LM, radial function, coefficient): called by the constructor
  // (public because device lambdas may not sit in constructors or private members).
  void fill_q(c64* qg, const std::vector<i32>& t_pair, const std::vector<i32>& t_lm, const std::vector<i32>& t_rad,
              const std::vector<i32>& t_L, const std::vector<double>& t_coef, const BetaView* views, int nrad,
              int lmax_aug);

 private:
  Device& dev_;
  RhoGrid& grid_;
  const AtomList& atoms_;
  const NonlocalProjectors& nl_;
  int nspin_, natoms_, nmax_ = 0, npair_max_ = 0;
  std::vector<double> qmat_, d0_;
  std::vector<int> nh_;                  // projector functions per species
  c64* d_qg_[kMaxSpecies] = {};          // per species: [npair][nhalf], null without augmentation
  // the half sphere: [nhalf] sphere indices of G and of -G (equal at G = 0), and the weights 2 or 1
  int nhalf_ = 0;
  i32 *d_half_ = nullptr, *d_half_neg_ = nullptr;
  double* d_half_w_ = nullptr;
  // the terms of Q_ij(G) of each species (pair, LM, radial function, L, Gaunt coefficient), kept on the
  // device for the strain derivative
  struct Terms {
    const i32 *pair = nullptr, *lm = nullptr, *rad = nullptr, *L = nullptr;
    const double* coef = nullptr;
    const BetaView* views = nullptr;
    int nterm = 0, nrad = 0, lmax = 0;
  };
  Terms terms_[kMaxSpecies];
  i32* d_atom_species_ = nullptr;        // [natoms]
  i32* d_species_nh_ = nullptr;          // [nspecies]
};

}  // namespace ldft
