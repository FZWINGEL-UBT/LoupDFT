#include "operators/species_tables.hpp"

#include "core/error.hpp"

namespace ldft {
namespace {

RadialTableView upload_table(Device& dev, const RadialTable& t) {
  double* d = dev.arena().alloc<double>(t.size());
  dev.upload(d, t.values().data(), static_cast<std::size_t>(t.size()) * sizeof(double));
  return {d, 1.0 / t.dq(), t.size(), t.parity()};
}

}  // namespace

SpeciesTables::SpeciesTables(Device& dev, const std::vector<Species>& species, const std::vector<FormFactors>& ff)
    : nspecies_(static_cast<int>(species.size())) {
  LDFT_REQUIRE(nspecies_ > 0 && nspecies_ <= kMaxSpecies, "between 1 and " << kMaxSpecies << " species are supported");
  LDFT_REQUIRE(ff.size() == species.size(), "form factors missing for a species");
  std::vector<SpeciesView> sv(nspecies_);
  std::vector<BetaView> bv, wv, qv;
  beta_off_.assign(1, 0);
  wfc_off_.assign(1, 0);
  qaug_off_.assign(1, 0);
  for (int s = 0; s < nspecies_; ++s) {
    sv[s].vloc_sr = upload_table(dev, ff[s].vloc_sr);
    sv[s].rho_core = upload_table(dev, ff[s].rho_core);
    sv[s].tau_core = upload_table(dev, ff[s].tau_core);
    sv[s].rho_atom = upload_table(dev, ff[s].rho_atom);
    sv[s].zval = species[s].zval;
    sv[s].vloc_g0 = ff[s].vloc_g0;
    sv[s].nlcc = species[s].nlcc ? 1 : 0;
    nlcc_.push_back(species[s].nlcc);
    zval_.push_back(species[s].zval);
    for (int b = 0; b < species[s].nbeta(); ++b) bv.push_back({upload_table(dev, ff[s].beta[b]), species[s].betas[b].l});
    beta_off_.push_back(static_cast<int>(bv.size()));
    for (std::size_t w = 0; w < species[s].wfcs.size(); ++w)
      wv.push_back({upload_table(dev, ff[s].wfc[w]), species[s].wfcs[w].l});
    wfc_off_.push_back(static_cast<int>(wv.size()));
    for (std::size_t q = 0; q < species[s].qfunc.size(); ++q)
      qv.push_back({upload_table(dev, ff[s].qaug[q]), species[s].qfunc[q].L});
    qaug_off_.push_back(static_cast<int>(qv.size()));
  }
  d_species_ = dev.arena().alloc<SpeciesView>(nspecies_);
  dev.upload(d_species_, sv.data(), sv.size() * sizeof(SpeciesView));
  d_betas_ = dev.arena().alloc<BetaView>(bv.empty() ? 1 : bv.size());
  if (!bv.empty()) dev.upload(d_betas_, bv.data(), bv.size() * sizeof(BetaView));
  d_wfcs_ = dev.arena().alloc<BetaView>(wv.empty() ? 1 : wv.size());
  if (!wv.empty()) dev.upload(d_wfcs_, wv.data(), wv.size() * sizeof(BetaView));
  d_qaug_ = dev.arena().alloc<BetaView>(qv.empty() ? 1 : qv.size());
  if (!qv.empty()) dev.upload(d_qaug_, qv.data(), qv.size() * sizeof(BetaView));
}

}  // namespace ldft
