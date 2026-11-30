// Layer 4 (solvers): k-points in windows, for cells whose wavefunctions of all k-points do not fit the card
// (the ACWF meshes: thousands of k-points of a one- to fourteen-atom cell).
//
// The blueprint keeps every (k, spin) channel in VRAM. Here the wavefunctions of all k-points live in host
// memory, and the device holds one window of consecutive k-points at a time: the basis is a view that
// moves (PwBasis::move_window), the projector table is rebuilt for it, and the solver, the Hamiltonian
// and the density builder are those of the window's size. An SCF step is two passes over the windows:
// the eigensolve (vectors up, solved, down again with their eigenvalues), then, once the occupations of
// all k-points are known, the density (vectors up, their weighted density added). The device memory no
// longer grows with the number of k-points beyond the basis arrays (36 bytes per plane wave and k-point).
//
// To the SCF loop it is an eigensolver over all k-points whose vectors cannot be asked for: what needs
// them (forces, stress, restarts from wavefunctions, DFT+U, an overlap operator, direct minimisation) is
// refused where the system is built. Norm-conserving data sets, double precision.
// The last window starts at nk - n: the k-points it shares with the one before are solved twice and enter
// the density once.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/density.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/nonlocal.hpp"
#include "solvers/eigensolver.hpp"

namespace ldft {

class KWindows : public Eigensolver {
 public:
  // all: the basis of every k-point (uploaded); window: the view the other objects were built on; nl, ham,
  // density, inner: the projectors, Hamiltonian, density builder and eigensolver of the window.
  KWindows(Device& dev, const PwBasis& all, PwBasis& window, NonlocalProjectors& nl, const AtomList& atoms,
           Hamiltonian& ham, DensityBuilder& density, Eigensolver& inner, int nspin);

  int nk() const { return all_.nk(); }
  const std::vector<double>& kweight() const { return all_.kweight(); }
  int nwindows() const { return nwin_; }

  int nband() const override { return inner_.nband(); }
  c64* psi() override;  // fails: the vectors of all k-points are not on the device
  const std::vector<double>& eigenvalues() const override { return eps_; }
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;
  bool vectors_changed() override { return true; }

  // rho[nspin][nfft] (and tau, if not null) of all k-points with the weights weight[nspin * nk][nband] (host).
  void build_density(const std::vector<double>& weight, double* rho, double* tau);

 private:
  int start(int j) const { return std::min(j * nkw_, all_.nk() - nkw_); }
  void move(int j);
  void upload(int j);
  void download(int j);

  Device& dev_;
  const PwBasis& all_;
  PwBasis& window_;
  NonlocalProjectors& nl_;
  const AtomList& atoms_;
  Hamiltonian& ham_;
  DensityBuilder& density_;
  Eigensolver& inner_;
  int nspin_, nkw_, nwin_, nb_, npw_;
  int at_ = -1;  // the window the device objects stand at
  std::vector<c64> host_;    // [nspin * nk][nband][npw_pad]
  std::vector<double> eps_;  // [nspin * nk][nband]
  double* d_w_ = nullptr;    // [nspin * nkw][nband]
  double* d_rho_ = nullptr;  // [nspin][nfft], a window's density
  double* d_tau_ = nullptr;
  bool random_ = true;
  unsigned seed_ = 1;
};

}  // namespace ldft
