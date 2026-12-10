// Layer 2 (crystal): one atomic species: the pseudopotential data on its radial mesh, in Hartree units.
#pragma once
#include <string>
#include <vector>

namespace ldft {

struct BetaProjector {
  int l = 0;
  int cutoff_index = 0;        // number of mesh points the projector extends over
  std::vector<double> rbeta;   // r * beta(r)
};

// One radial augmentation function of an ultrasoft data set: r^2 Q^L_ij(r) for the projector pair ib <= jb
// and the angular momentum L of the charge (|l_i - l_j| <= L <= l_i + l_j in steps of two).
struct AugmentationFunction {
  int ib = 0, jb = 0, L = 0;
  std::vector<double> q;
};

struct AtomicWfc {
  int l = 0;
  double occupation = 0.0;
  std::string label;
  std::vector<double> rchi;    // r * chi(r)
};

// GIPAW reconstruction data (PP_GIPAW): one valence channel's all-electron and pseudo partial waves,
// r phi(r) and r phi~(r) (PP_GIPAW_WFS_AE / _PS), with its cutoff radii (Bohr).
struct GipawOrbital {
  int l = 0;
  std::string label;
  double rc = 0.0, rc_us = 0.0;
  std::vector<double> ae, ps;
};

// One all-electron core orbital r R(r) of PP_GIPAW_CORE_ORBITALS (a filled shell: 2 (2 l + 1) electrons).
struct GipawCoreOrbital {
  int n = 0, l = 0;
  std::string label;
  std::vector<double> u;
};

class Species {
 public:
  // Reads a UPF version 2 file: norm-conserving, or ultrasoft with its augmentation functions given on the
  // mesh (PP_QIJ without pseudised inner parts, or PP_QIJL), or PAW (ultrasoft, plus the partial waves and
  // the all-electron atom's core density and local potential).
  static Species from_upf(const std::string& path);

  std::string path, element, functional, pseudo_type;
  double zval = 0.0;
  bool nlcc = false;
  int lmax = -1;

  std::vector<double> r, rab;      // mesh and dr/di
  double dx = 0.0;                 // the logarithmic mesh's step (PP_MESH dx; 0 when the file has none)
  std::vector<double> vloc;        // local potential, Ha
  std::vector<double> rho_core;    // core charge density (true density, not times 4 pi r^2); empty without NLCC
  std::vector<double> core_tau;    // the model core's tau (FormFactors::model_core_tau; msh() points), meta-GGAs
  std::vector<double> rho_atom;    // 4 pi r^2 rho(r) of the pseudo-atom
  std::vector<BetaProjector> betas;
  std::vector<double> dij;         // [nbeta][nbeta], Ha
  std::vector<AtomicWfc> wfcs;
  // ultrasoft: the charge of a pair of projector functions is augmented by Q_ij(r), and the wavefunctions
  // are orthonormal with the overlap S = 1 + sum |beta_i> q_ij <beta_j|, q_ij = int Q_ij
  bool ultrasoft = false;
  std::vector<AugmentationFunction> qfunc;
  std::vector<double> qqq;         // [nbeta][nbeta]: int Q_ij as the file states it (the engine integrates qfunc)
  // PAW: r phi_i(r) and r phi~_i(r) of the all-electron and pseudo partial waves (PP_AEWFC.i, PP_PSWFC.i, one
  // per projector), the all-electron core density (true density, PP_AE_NLCC) and local potential (Ha,
  // PP_AE_VLOC), the partial waves' occupations in the atom (PP_OCCUPATIONS), the augmentation's shape and
  // cutoff index (PP_AUGMENTATION shape, iraug: points 0 .. iraug - 1), its multipoles
  // [lmax_aug + 1][nbeta][nbeta] (PP_MULTIPOLES) and the core energy (Ha; 0 when the file has none)
  bool paw = false;
  std::vector<std::vector<double>> ae_wfc, ps_wfc;
  std::vector<double> ae_core, ae_vloc, paw_occ, multipoles;
  // The all-electron core's kinetic energy density (true density units, for meta-GGAs) from the core
  // orbitals of PP_GIPAW_CORE_ORBITALS, filled shells: tau_c = sum occ / (8 pi) (R'^2 + l (l + 1) R^2 / r^2),
  // R = u / r. Empty when the file has no core orbitals or they do not give PP_AE_NLCC (to 1e-6 of the core
  // charge): the one-centre terms then take the core's von Weizsaecker form.
  std::vector<double> ae_core_tau;
  // GIPAW (NMR): the file's PP_GIPAW section; has_gipaw when it carries valence orbitals (or, for PAW, the
  // partial waves serve: paw_as_gipaw). gipaw_vloc_ae / _ps: PP_GIPAW_VLOCAL_AE / _PS in Ha (empty if absent).
  bool has_gipaw = false, paw_as_gipaw = false;
  std::vector<GipawOrbital> gipaw_orbitals;
  std::vector<GipawCoreOrbital> gipaw_core;
  std::vector<double> gipaw_vloc_ae, gipaw_vloc_ps;
  std::string aug_shape;
  int iraug = 0, lmax_aug = 0;
  double aug_cutoff_r = 0.0;      // PP_AUGMENTATION cutoff_r (Bohr; 0 if absent): PAW-as-GIPAW radius
  double core_energy = 0.0;

  int mesh() const { return static_cast<int>(r.size()); }
  int nbeta() const { return static_cast<int>(betas.size()); }
  // number of projector functions (beta, m)
  int nproj() const {
    int n = 0;
    for (const auto& b : betas) n += 2 * b.l + 1;
    return n;
  }
  // Mesh points used for integrals of the local part and the densities: up to the first r > 10 Bohr,
  // made odd (Quantum ESPRESSO's msh).
  int msh() const;
  // Mesh points the projector integrals run over (largest cutoff index of the betas; QE's kkbeta).
  int kkbeta() const;
};

}  // namespace ldft
