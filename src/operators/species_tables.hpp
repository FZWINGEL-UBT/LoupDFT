// Layer 3 (operators): the species' radial tables on the device.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/form_factors.hpp"
#include "crystal/species.hpp"
#include "numerics/radial_table.hpp"

namespace ldft {

inline constexpr int kMaxSpecies = 16;

struct SpeciesView {
  RadialTableView vloc_sr, rho_core, rho_atom, tau_core;
  double zval, vloc_g0;
  int nlcc;
};

struct BetaView {
  RadialTableView table;
  int l;
};

class SpeciesTables {
 public:
  SpeciesTables(Device& dev, const std::vector<Species>& species, const std::vector<FormFactors>& ff);

  int nspecies() const { return nspecies_; }
  const SpeciesView* d_species() const { return d_species_; }  // device array [nspecies], tables on the device
  const BetaView* d_betas() const { return d_betas_; }         // device array [nbeta_total]
  // betas of species s: [beta_offset(s), beta_offset(s + 1))
  int beta_offset(int s) const { return beta_off_[s]; }
  int nbeta_total() const { return beta_off_.back(); }
  // atomic wavefunctions of species s: [wfc_offset(s), wfc_offset(s + 1)) of d_wfcs()
  const BetaView* d_wfcs() const { return d_wfcs_; }
  int wfc_offset(int s) const { return wfc_off_[s]; }
  // augmentation tables of species s: [qaug_offset(s), qaug_offset(s + 1)) of d_qaug(), in the order of
  // Species::qfunc; the view's l is the L of the function
  const BetaView* d_qaug() const { return d_qaug_; }
  int qaug_offset(int s) const { return qaug_off_[s]; }
  bool nlcc(int s) const { return nlcc_[s]; }
  double zval(int s) const { return zval_[s]; }

 private:
  int nspecies_ = 0;
  std::vector<int> beta_off_, wfc_off_, qaug_off_;
  std::vector<bool> nlcc_;
  std::vector<double> zval_;
  SpeciesView* d_species_ = nullptr;
  BetaView* d_betas_ = nullptr;
  BetaView* d_wfcs_ = nullptr;
  BetaView* d_qaug_ = nullptr;
};

}  // namespace ldft
