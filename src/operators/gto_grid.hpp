// Layer 3 (operators): exchange-correlation over a Gaussian basis on a molecular grid (PLAN.md section 14).
//
// Points (x, y, z, weight) from the caller (PySCF's Becke grids for now). Per block of ng points the
// spherical AO values and gradients Phi (4 ng x nao, column-major: rows c ng + g for component c = value,
// d/dx, d/dy, d/dz) come from the Cartesian shells and one product with cart2sph. Then for a closed-shell
// density D: rho = sum Phi0 (Phi0 D), grad rho = 2 sum Phi_a (Phi0 D), the functional per point, and
//   V_mn = sum_g w [vrho phi_m phi_n + 2 vsigma grad rho . (grad phi_m phi_n + phi_m grad phi_n)].
// The GIAO term (London orbitals: the imaginary part of the field derivative of V,
//   g_x,m = (R_m x r)_x / 2 phi_m, V^(x)_mn = int v[g_x,m phi_n] - (m <-> n)) has the same layout.
// Functionals: Slater + PW92 (LDA), PBE, each part scaled (PBE0: exchange 0.75, the rest in the caller's K).
#pragma once

#include <vector>

#include "core/device.hpp"
#include "numerics/gto_coulomb.hpp"

namespace ldft::gto {

constexpr int kMaxGridCart = 28;  // Cartesian functions of an orbital shell (l <= 6)

enum GtoXcKind : int { kGtoLda = 0, kGtoPbe = 1 };

struct GtoXc {
  int kind = kGtoPbe;
  double x_scale = 1.0, c_scale = 1.0;
};

class GtoGrid {
 public:
  // shells: Cartesian shells (cart offsets set), c2s ncart x nao row-major; centres: nao x 3 (the AOs' atoms);
  // points: npoints x 4 (x, y, z, w).
  GtoGrid(Device& dev, const std::vector<Shell>& shells, const std::vector<double>& exps,
          const std::vector<double>& coefs, const std::vector<double>& c2s, int nao, const std::vector<double>& centres,
          const std::vector<double>& points, int block = 0);

  int nao() const { return nao_; }
  // d, v: device nao x nao; returns (E_xc, electrons). v is overwritten.
  std::pair<double, double> vxc(const GtoXc& xc, const double* d, double* v);
  // v: device 3 x nao x nao (antisymmetric), overwritten.
  void vxc_giao(const GtoXc& xc, const double* d, double* v);

  // Phi of points [p0, p0 + n) into phi (4 n x nao), each shell's spherical transform applied in the kernel:
  // public for the device lambdas.
  void eval_ao(int p0, int n, double* phi);

 private:
  Device& dev_;
  int nshell_ = 0, ncart_ = 0, nao_ = 0, npoints_ = 0, block_ = 0;
  bool cartesian_ = false;
  Shell* shells_ = nullptr;
  int* sph_ = nullptr;  // each shell's first spherical function
  double *exps_ = nullptr, *coefs_ = nullptr, *c2s_ = nullptr, *centres_ = nullptr, *points_ = nullptr;
};

}  // namespace ldft::gto
