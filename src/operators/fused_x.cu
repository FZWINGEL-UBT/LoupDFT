#include "operators/fused_x.hpp"

#include "core/error.hpp"
#include "operators/fused_x_generated.cuh"

namespace ldft {

bool fused_x_supported(int nx) {
  for (int n : fusedx::kLengths)
    if (n == nx) return true;
  return false;
}

template <class R>
void fused_x_local(const Device& dev, int nx, Cplx<R>* box, int nbox, i64 yz, int mx, const Cplx<R>* field,
                   bool paired) {
  LDFT_REQUIRE(nbox > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx, "fused x transform: bad arguments");
  fusedx::launch(dev, nx, box, static_cast<i64>(nbox) * yz, yz, mx, field, paired);
}

template void fused_x_local<float>(const Device&, int, c32*, int, i64, int, const c32*, bool);
template void fused_x_local<double>(const Device&, int, c64*, int, i64, int, const c64*, bool);

}  // namespace ldft
