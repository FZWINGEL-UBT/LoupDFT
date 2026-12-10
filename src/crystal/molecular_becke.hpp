#pragma once
#include <cmath>
#include <cuda_runtime_api.h>
namespace ldft::molecular {
// Bragg radii in Angstrom. Only ratios enter the Treutler adjustment.
__host__ __device__ inline double chno_bragg(int z){
  return z==1?.35:z==6?.70:z==7?.65:.60;
}
__host__ __device__ inline double treutler_adjustment(int a,int b){
  double ratio=sqrt(chno_bragg(b)/chno_bragg(a));
  return .25*(ratio-1./ratio); // All CHNO pairs lie inside [-0.5, 0.5].
}
}
