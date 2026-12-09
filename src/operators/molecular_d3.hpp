#pragma once
#include "core/device.hpp"
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
// Isolated CHNO, pairwise wB97M-D3(BJ). Atomic units. Overwrites gradient.
double molecular_d3(Device& dev,const Nucleus* nuclei,int n,double* gradient);
}
