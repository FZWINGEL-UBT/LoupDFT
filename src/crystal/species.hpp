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

class Species {
 public:
  // Reads a UPF version 2 file: norm-conserving, or ultrasoft with its augmentation functions given on the
  // mesh (PP_QIJ without pseudised inner parts, or PP_QIJL). PAW data sets are refused for now.
  static Species from_upf(const std::string& path);

  std::string path, element, functional, pseudo_type;
  double zval = 0.0;
  bool nlcc = false;
  int lmax = -1;

  std::vector<double> r, rab;      // mesh and dr/di
  std::vector<double> vloc;        // local potential, Ha
  std::vector<double> rho_core;    // core charge density (true density, not times 4 pi r^2); empty without NLCC
  std::vector<double> rho_atom;    // 4 pi r^2 rho(r) of the pseudo-atom
  std::vector<BetaProjector> betas;
  std::vector<double> dij;         // [nbeta][nbeta], Ha
  std::vector<AtomicWfc> wfcs;
  // ultrasoft: the charge of a pair of projector functions is augmented by Q_ij(r), and the wavefunctions
  // are orthonormal with the overlap S = 1 + sum |beta_i> q_ij <beta_j|, q_ij = int Q_ij
  bool ultrasoft = false;
  std::vector<AugmentationFunction> qfunc;
  std::vector<double> qqq;         // [nbeta][nbeta]: int Q_ij as the file states it (the engine integrates qfunc)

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
