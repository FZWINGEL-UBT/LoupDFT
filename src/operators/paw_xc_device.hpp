// Layer 3 (operators): the exchange-correlation part of the PAW one-centre terms on the device.
//
// PawOneCentre::xc_part for many atoms' parts (all-electron or pseudo) of one species at once, with the same
// discretisation: the densities in the directions of the product grid and their gradients (the radial one by
// Quantum ESPRESSO's three-point rule), the functional at every point (paw_xc_point.hpp; one thread per part,
// direction and radial point), then the potential's harmonics as sums over the directions. The divergence of
// the gradient term is the host's two projections in one: projecting h onto the harmonics up to lmax_rho + 2,
// taking the angular divergence in the directions and projecting that onto the density's harmonics is, per
// component, one matrix over the directions (B_phi, B_theta below, formed on the host from the tables).
// In double precision it agrees with the host version to rounding. In single precision (for the SCF steps
// whose wavefunctions are single-precision, on devices whose double precision is slow) every table, point
// and harmonic is a float; the densities arrive and the energies and potentials leave in double, the
// energy's sum over the points is taken in double.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "operators/paw.hpp"

namespace ldft {

class PawXcDevice {
 public:
  PawXcDevice(Device& dev, const std::vector<PawOneCentre::SpeciesData>& data, int nspin, int xc, int xc_lda);

  // nc parts of atoms of species sp, all-electron (ae) or pseudo: their densities rho [nc][nspin][l1][mesh]
  // (host; r^2 included, without the core) -> exc[nc] and, with vxc, the potential's harmonics
  // [nc][nspin][l1][mesh] (host). single: in single precision. Synchronises.
  void run(int sp, bool ae, int nc, const double* rho, double* exc, double* vxc, bool single = false) const;
  const Device& device() const { return *dev_; }

  // The device tables of one species in one precision.
  template <class R>
  struct Ptrs {
    const R *r2 = nullptr, *ir2 = nullptr, *ir3 = nullptr, *sw = nullptr;  // [mesh]: r^2, 1/r^2, 1/r^3, Simpson
    const R *cs_ae = nullptr, *cs_ps = nullptr;                          // [mesh]: the cores / nspin
    // QE's radial gradient as g_k = sm_k f_(k-1) + s0_k f_k + sp_k f_(k+1) [mesh], at k = 0 over f_0 .. f_3 (e0)
    const R *sm = nullptr, *s0 = nullptr, *sp = nullptr, *e0 = nullptr;
    const R* ist = nullptr;                                     // [nx]: 1 / sin theta
    const R *y = nullptr, *dp = nullptr, *dt = nullptr;         // [nx][l1]: Y, dY/dphi / sin, dY/dtheta
    const R *w = nullptr, *bp = nullptr, *bt = nullptr;         // [l1][nx]: w Y; the divergence's B
  };
  struct Tables {
    int mesh = 0, l1 = 0, nx = 0;
    // points evaluated: [0, kx) (SpeciesData::xc_end), the tails' energies added; the potential on [0, kd)
    int kx = 0, kd = 0;
    double tail_ae = 0.0, tail_ps = 0.0;
    Ptrs<double> d;
    Ptrs<float> f;
    std::vector<double> ww;  // host copy of the direction weights
  };
  // run() in the precision R (public for its device lambdas)
  template <class R>
  void run_as(const Tables& T, const Ptrs<R>& p, bool ae, int nc, const double* rho, double* exc, double* vxc) const;

 private:
  Device* dev_;
  int ns_, xc_, xc_lda_;
  bool gga_;
  std::vector<Tables> t_;
};

}  // namespace ldft
