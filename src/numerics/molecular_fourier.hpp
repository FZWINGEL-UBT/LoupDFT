#pragma once
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
struct FourierMode { double k[3], weight; };
cudaError_t fourier_pair_matrix(cudaStream_t, const Gaussian*, const Primitive*, int,
                                FourierMode, double*, const int*, double*);
}
