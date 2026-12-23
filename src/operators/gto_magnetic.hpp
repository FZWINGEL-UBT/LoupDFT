// Layer 3 (operators): one-electron terms of molecular GIAO shielding.
#pragma once

#include <chrono>

#include "operators/gto_df.hpp"

namespace ldft::gto {

// Point-charge, all-electron Hamiltonian and London-orbital field derivatives.
struct CoreGiao {
  int natm, lmax;
  const double *centres, *charges;  // host [atom,3] in bohr, positive Z[atom]
  double* out;  // host [8,nao,nao] row-major: S, H, S1_xyz, H1_xyz

  // Each rank writes only the AO rows belonging to its contiguous shell interval.
  void integrate(Device& dev, const GtoDf::DevBasis& orb, const double* rys, int rank, int size) const;
};

struct NuclearShielding {
  int natm, lmax;
  double zeta;  // Gaussian inverse-radius exponent; zero for a point
  const double *centres, *dm, *d1;  // host [atom,3], [v,u], [field,v,u]
  double* out;  // host [atom, dia/para, field, moment], atomic units

  // Instead of host dm/d1: device Co (column-major), then three A (row-major),
  // each nao x nocc. On entry to GtoMgpu these live on the root.
  int nocc = 0;
  const double* factors = nullptr;
  std::chrono::steady_clock::time_point* contraction_start = nullptr;
  const double* zetas = nullptr;  // optional host [atom], overrides uniform zeta

  // Each rank owns complete tensors for [begin,end). No matrix reduction across ranks.
  void contract(Device& dev, const GtoDf::DevBasis& orb, const double* rys, double* d_mat, int begin, int end) const;
};

// Host-only effective shielding, also usable on archival totals without an active molecular handle.
void magnetic_contract(int n, const double* sites, int m, const double* probes, const double* zeta,
                       double p, double q, double ppm, int nc, const double* c, int nd, const double* d,
                       double* out, bool combine);
void magnetic_readout(int n, const double* sites, const double* z, int m, const double* probes,
                      const double* zeta, double p, double q, double ppm, const double* weights,
                      const double* point, const double* high, const double* low, double* out, double* chi);

}  // namespace ldft::gto
