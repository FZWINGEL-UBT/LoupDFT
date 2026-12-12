// Layer 5: plane-wave transition Gram matrices for one momentum transfer.
#pragma once
#include <cstddef>
#include <vector>

#include "operators/wave_fft.hpp"

namespace ldft {

// Sufficient scratch beyond the two outputs: two orbital slots, a gain grid and two
// weighted product slots. Pass wf.basis() (the actual transform grid and storage).
inline std::size_t periodic_gram_bytes(const PwBasis& basis) {
  const auto rows = basis.gamma_half() ? basis.nfft() / 2 : basis.nfft();
  const auto orbital = basis.gamma_half() ? sizeof(double) : sizeof(c64);
  return 5 * 256 + 3 * rows * sizeof(c64) + 2 * basis.nfft() * orbital;
}

// Columns [B_+(G,k), conj(B_-(-G,k))], t=((k*(nocc-ncore)+i-ncore)*(nbands-nocc)+a-nocc).
// Packed real Gamma needs only B_+. kplus/minus index the actual stored k +/- q modulo lattice
// vectors. psi uses wf's storage; full supplies the unreduced Miller sets even at real Gamma.
// Outputs: upper triangles of column-major n x n device matrices (double at real Gamma, c64
// otherwise), with 1/Nk but no spin or outer q weight. The returned physical support count
// excludes the head and counts both signs even if only half the rows were stored.
template <class T>
int periodic_gram(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands, int nocc,
                  int ncore, const Vec3& q, const std::vector<int>& kplus, const std::vector<int>& kminus,
                  double omega, T* gram, T* lr);

}  // namespace ldft
