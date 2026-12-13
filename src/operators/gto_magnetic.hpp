// Layer 3 (operators): nuclear terms of molecular GIAO shielding.
#pragma once

#include <chrono>

#include "operators/gto_df.hpp"

namespace ldft::gto {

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

  // Each rank owns complete tensors for [begin,end). No matrix reduction across ranks.
  void contract(Device& dev, const GtoDf::DevBasis& orb, const double* rys, double* d_mat, int begin, int end) const;
};

}  // namespace ldft::gto
