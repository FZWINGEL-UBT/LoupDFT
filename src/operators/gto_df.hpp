// Layer 3 (operators): density-fitted Coulomb and exchange over a Gaussian basis (PLAN.md section 14).
//
// B_P,mn = sum_Q W_PQ (Q | m n) with W = M^(-1/2) (or its pseudo-inverse) of the auxiliary metric
// M_PQ = (P|Q), all in real spherical functions (cart2sph matrices from the caller). Then
//   J[D]_mn = sum_P B_P,mn sum_kl B_P,kl D_kl,
//   K[X, Y]_mn = sum_P (B_P X)_mi (B_P Y)_ni   (K of the density D = X Y^T; any X, Y with the same columns).
// B is stored whole on the device: naux matrices nao x nao, column-major (naux nao^2 doubles).
#pragma once

#include <vector>

#include "core/device.hpp"
#include "numerics/gto_coulomb.hpp"

namespace ldft::gto {

struct HostBasis {
  std::vector<Shell> shells;  // cart: offsets filled by the constructor
  std::vector<double> exps, coefs;
  std::vector<double> c2s;  // ncart x nsph, row-major
  int nsph = 0;
};

class GtoDf {
 public:
  GtoDf(Device& dev, HostBasis orb, HostBasis aux);

  int nao() const { return orb_.nsph; }
  int naux() const { return aux_.nsph; }
  // The auxiliary metric in spherical functions (naux x naux, row-major), on the host.
  std::vector<double> metric();
  // Builds B with the fitting matrix W (naux x naux, row-major, host).
  void build(const std::vector<double>& w);
  // d: device nao x nao (symmetric or not: J uses it as given); j: device nao x nao.
  void coulomb(const double* d, double* j);
  // x, y: device nao x ncol column-major; k += K[X, Y] (device nao x nao, column-major).
  void exchange(const double* x, const double* y, int ncol, double* k);
  const double* b() const { return b_; }

 private:
  struct DevBasis {
    Shell* shells = nullptr;
    double *exps = nullptr, *coefs = nullptr, *c2s = nullptr;  // c2s: ncart x nsph column-major
    int nshell = 0, ncart = 0, nsph = 0;
  };
  DevBasis upload(HostBasis& h);

  Device& dev_;
  HostBasis orb_h_, aux_h_;
  DevBasis orb_, aux_;
  Shell* unit_ = nullptr;  // the constant-1 shell (metric)
  double* rys_ = nullptr;
  double* b_ = nullptr;
};

}  // namespace ldft::gto
