#include "operators/fused_x.hpp"

#include "core/error.hpp"
#include "operators/fused_x_generated.cuh"

namespace ldft {

bool fused_x_supported(int nx) {
  for (int n : fusedx::kLengths)
    if (n == nx) return true;
  return false;
}

bool fused_x_coop_supported(int nx) {
  for (int n : fusedx::kCoopLengths)
    if (n == nx) return true;
  return false;
}

template <class R>
void fused_x_local(const Device& dev, int nx, Cplx<R>* box, int nbox, i64 yz, int mx, const Cplx<R>* field, i64 n,
                   i64 first, i64 per_field, bool paired, bool coop) {
  LDFT_REQUIRE(nbox > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && per_field > 0, "fused x transform: bad arguments");
  if (coop) fusedx::launch_coop(dev, nx, box, nbox, yz, mx, field, n, first, per_field, paired);
  else fusedx::launch(dev, nx, box, nbox, yz, mx, field, n, first, per_field, paired);
}

template <class R>
void fused_x_pair(const Device& dev, int nx, Cplx<R>* box, int nb, i64 yz, int mx, const Cplx<R>* field, i64 n,
                  i64 first, i64 per_field) {
  LDFT_REQUIRE(nb > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && per_field > 0, "fused x transform: bad arguments");
  fusedx::launch_pair(dev, nx, box, nb, yz, mx, field, n, first, per_field);
}

template void fused_x_local<float>(const Device&, int, c32*, int, i64, int, const c32*, i64, i64, i64, bool, bool);
template void fused_x_local<double>(const Device&, int, c64*, int, i64, int, const c64*, i64, i64, i64, bool, bool);
template void fused_x_pair<float>(const Device&, int, c32*, int, i64, int, const c32*, i64, i64, i64);
template void fused_x_pair<double>(const Device&, int, c64*, int, i64, int, const c64*, i64, i64, i64);

}  // namespace ldft
