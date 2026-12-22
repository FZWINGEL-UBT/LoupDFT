// Layer 4: a rank's spin-major orbitals live on the host. A single (k,spin)
// view of the basis, Hamiltonian and CheFSI vectors lives on the device.
#pragma once
#include <memory>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "operators/density.hpp"
#include "operators/hubbard.hpp"
#include "solvers/streamed_chefsi.hpp"

namespace ldft {

class ChannelDriver final : public Eigensolver {
 public:
  ChannelDriver(Device& dev, const PwBasis& all, PwBasis& view, NonlocalProjectors& nl, const AtomList& atoms,
                Hamiltonian& ham, DensityBuilder& density, HubbardU* hubbard, int nspin, int nb, int tile, int degree);

  int nband() const override { return inner_.nband(); }
  c64* psi() override;
  const std::vector<double>& eigenvalues() const override { return eps_; }
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;
  void set_potential(const double* veff) { veff_ = veff; }  // [nspin][nfft], device
  i64 host_bytes() const { return static_cast<i64>(eps_.size()) * all_.npw_pad() * sizeof(c64); }

  // One pass over all channels for the density, optional LDOS and Hubbard occupations.
  // Device weights are rank-local [spin][k][band] and already contain the global k weight.
  void build_density(const double* weights, double* rho, const double* dos_weights, double* ldos,
                     std::vector<double>& ns);
  std::pair<double, double> output_residual(const std::vector<double>& occupations, const double* veff);

  // Start at the previous pass's last X. Visit both spins of a k together so
  // neither the projector shapes nor the basis need refreshing between them.
  template <class F>
  void visit(F f) {
    LDFT_REQUIRE(!cold_, "streamed: no solved orbitals");
    const bool reverse = resident_ == nks_ - 1;
    for (int j = 0; j < nks_; ++j) {
      const int ks = channel(j, reverse);
      select(ks);
      f(ks, ks / all_.nk(), inner_.psi());
    }
  }

 private:
  int channel(int j, bool reverse) const {
    const int i = reverse ? nks_ - 1 - j : j;
    return (i % nspin_) * all_.nk() + i / nspin_;
  }
  void select(int ks);
  void save();
  Device& dev_;
  const PwBasis& all_;
  PwBasis& view_;
  NonlocalProjectors& nl_;
  const AtomList& atoms_;
  Hamiltonian& ham_;
  DensityBuilder& density_;
  HubbardU* hubbard_;
  StreamedChefsi inner_;
  int nspin_, nks_, tile_;
  std::size_t stride_;  // complex coefficients per channel, including plane-wave padding
  std::unique_ptr<c64[]> orbitals_;
  std::vector<double> eps_, weights_;
  const double* veff_ = nullptr;
  unsigned seed_ = 1;
  bool cold_ = true, dirty_ = false;
  int resident_ = -1, k_ = 0;
};

}  // namespace ldft
