#pragma once
#include "core/gpu_api.hpp"

namespace ldft::gto {
// Scalar low-range dRPA is 2 g_2, not the exact LR electron gas. Restore
// its actual (native fitted) homogeneous subtraction near the gas limit.
// Compare PGG (PRL 76, 1212, 1996), Furche (JCP 129, 114105, 2008) and
// the iso-orbital beta indicator of Furness & Sun, PRB 99, 041119 (2019).
// Not a real-space two-electron PGG kernel. A=tau-tauW, B=tauW+tauUEG;
// W=4 A^2 B^2/(A^2+B^2)^2 is stationary at W=1 (gas) and W=0 (iso).
// No gradient or charge weights at the whole-molecule level.
LDFT_HD inline void bulk_lr_rematch(double n, double sigma, double tau, double k, double rs,
                                   double delta, double ddelta, double& e, double& dr, double& ds, double& dt) {
  const double tw = sigma/(8.*n), tu = .3*k*k*n;
  const double a = tau-tw, b = tu+tw;
  const double inv = 1./(a*a+b*b);
  const double p = 2.*a*b*inv, w = p*p;
  const double fac = 4.*p*(b*b-a*a)*inv*inv;
  const double wa = b*fac, wb = -a*fac;
  e += n*w*delta;
  dr += w*(delta-rs*ddelta/3.)+delta*(wa*tw+wb*(5.*tu/3.-tw));
  ds += delta*(wb-wa)/8.;
  dt += n*delta*wa;
}
}  // namespace ldft::gto
