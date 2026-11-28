// Layer 4 (solvers): density mixing on the density sphere (device).
//
// The mixed variables are the charge rho = rho_up + rho_dn and, for nspin = 2, the magnetisation
// m = rho_up - rho_dn, as coefficients on the density sphere. Anderson (Pulay) mixing over a history of
// residuals R = rho_out - rho_in, with inner products weighted by the Coulomb-emphasising metric
// (G^2 + q1^2) / G^2, and the preconditioned step
//   charge:        alpha G^2 / (G^2 + q0^2)   (Kerker; q0 = 0 gives plain linear mixing)
//   magnetisation: alpha_mag                   (no long-wavelength suppression)
// The history is restarted when its Gram matrix becomes ill-conditioned.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/pw_basis.hpp"

namespace ldft {

struct MixerOptions {
  double alpha = 0.6;      // charge mixing fraction
  double alpha_mag = 1.0;  // magnetisation mixing fraction
  double kerker_q0 = 0.0;  // Bohr^-1; 0: no Kerker damping
  double metric_q1 = 0.8;  // Bohr^-1 (about 1.5 A^-1)
  int history = 8;
};

class Mixer {
 public:
  Mixer(Device& dev, const PwBasis& basis, int ncomp, const MixerOptions& opt);

  // x_in, x_out: [ncomp][ng] on the device (component 0 the charge, component 1 the magnetisation).
  // Writes the next input into x_next (may alias x_in). Returns the weighted residual norm.
  double mix(const c64* x_in, const c64* x_out, c64* x_next);
  void reset() { count_ = 0; }
  int history_size() const { return count_; }
  // Weighted inner product (real part). Public because it holds a device lambda (nvcc refuses those in
  // private member functions).
  double dot(const c64* a, const c64* b) const;

 private:
  Device& dev_;
  const PwBasis& basis_;
  int ncomp_, ng_;
  MixerOptions opt_;
  i64 len_;
  c64* hist_x_;   // [history][len]: differences of inputs
  c64* hist_r_;   // [history][len]: differences of residuals
  c64* last_x_;   // previous input
  c64* last_r_;   // previous residual
  c64* res_;      // work
  int count_ = 0, head_ = 0;
  bool have_last_ = false;
};

}  // namespace ldft
