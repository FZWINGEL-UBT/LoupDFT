// Layer 1 (numerics): a radial function tabulated on a uniform grid q_i = i dq, read by 6-point
// Lagrange interpolation (host and device). With dq = 0.01 and the smooth form factors of
// pseudopotentials the interpolation error is of order 1e-12 relative.
//
// Quantum ESPRESSO reads the same tables by cubic interpolation; the difference to this scheme is of
// order 1e-9 Ha in total energies (measured on LiF and Si, 28 November 2026).
#pragma once
#include <vector>

#include "core/types.hpp"

namespace ldft {

struct RadialTableView {
  const double* v;  // values at q = i * dq, i = 0..n-1
  double inv_dq;
  int n;
  int parity;       // +1: f(-q) = f(q), -1: f(-q) = -f(q) (stencils near q = 0 are then centred), 0: unknown
};

// Value of the interpolant at q (0 <= q <= (n - 4) dq). With `deriv` also d/dq.
LDFT_HD inline double table_eval(const RadialTableView& t, double q, double* deriv = nullptr) {
  const double s = q * t.inv_dq;
  int i0 = static_cast<int>(s) - 2;
  if (i0 < 0 && t.parity == 0) i0 = 0;
  if (i0 > t.n - 6) i0 = t.n - 6;
  const double x = s - i0;  // position in units of dq relative to node i0, nodes at 0..5
  // Lagrange basis on nodes 0..5: L_j(x) = prod_{m != j} (x - m) / (j - m)
  const double d[6] = {x, x - 1.0, x - 2.0, x - 3.0, x - 4.0, x - 5.0};
  const double w[6] = {-1.0 / 120.0, 1.0 / 24.0, -1.0 / 12.0, 1.0 / 12.0, -1.0 / 24.0, 1.0 / 120.0};
  double val = 0.0, der = 0.0;
  for (int j = 0; j < 6; ++j) {
    double p = 1.0;
    for (int m = 0; m < 6; ++m)
      if (m != j) p *= d[m];
    const int node = i0 + j;
    const double fj = node >= 0 ? t.v[node] : t.parity * t.v[-node];
    val += w[j] * p * fj;
    if (deriv) {
      double dp = 0.0;
      for (int k = 0; k < 6; ++k) {
        if (k == j) continue;
        double pk = 1.0;
        for (int m = 0; m < 6; ++m)
          if (m != j && m != k) pk *= d[m];
        dp += pk;
      }
      der += w[j] * dp * fj;
    }
  }
  if (deriv) *deriv = der * t.inv_dq;
  return val;
}

// Host-side owner of a table.
class RadialTable {
 public:
  RadialTable() = default;
  RadialTable(double dq, std::vector<double> values, int parity) : dq_(dq), parity_(parity), v_(std::move(values)) {}
  RadialTableView view() const { return {v_.data(), 1.0 / dq_, static_cast<int>(v_.size()), parity_}; }
  int parity() const { return parity_; }
  double dq() const { return dq_; }
  int size() const { return static_cast<int>(v_.size()); }
  const std::vector<double>& values() const { return v_; }
  double qmax() const { return dq_ * (static_cast<int>(v_.size()) - 4); }

 private:
  double dq_ = 0.0;
  int parity_ = 0;
  std::vector<double> v_;
};

}  // namespace ldft
