#include "screened_molecular_grid.hpp"
#include "molecular_grid.hpp"
#include "core/parallel_for.cuh"

namespace ldft::molecular {
void screened_xc_grid(Device& dev,const GridTiles& tiles,const int* indices,
                      const Gaussian* basis,int n,const Primitive* primitives,const double* points,
                      const double* occupied,int nocc,double* energy,double* potential,
                      const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,double* gradient){
  if(!tiles.largest)return;
  ArenaScope scope(dev.arena());auto& ar=dev.arena();
  int cap=tiles.largest;
  auto* local_basis=ar.alloc<Gaussian>(cap);
  auto* coefficients=ar.alloc<double>(i64(cap)*nocc);
  auto* local_owner=gradient?ar.alloc<int>(cap):nullptr;
  auto* block=gradient?nullptr:ar.alloc<double>(i64(cap)*cap);
  // The occupied projection can be wider than the retained AO set on a far-field tile.
  auto* scratch=ar.alloc<double>(128LL*(8*cap+4*std::max(cap,nocc)+6));
  for(const auto& tile:tiles.tiles){
    int k=tile.active;
    if(!k)continue;
    const auto* rows=indices+tile.first_basis;
    parallel_for(dev,k,[=] __device__(i64 i){
      local_basis[i]=basis[rows[i]];
      if(local_owner)local_owner[i]=ao_owner[rows[i]];
    });
    parallel_for(dev,i64(k)*nocc,[=] __device__(i64 i){coefficients[i]=occupied[rows[i%k]+(i/k)*n];});
    const double* xyz=points+4LL*tile.point;
    const bool emulated=dev.begin_gemm(4.*tile.count*k*(gradient?nocc:k));
    if(gradient){
      LDFT_CUDA(xc_force_tile(dev.blas(),local_basis,k,primitives,atoms,nat,local_owner,
                  grid_owner+tile.point,xyz,tile.count,coefficients,nocc,scratch,energy,gradient));
    }else{
      dev.zero(block,i64(k)*k*sizeof(double));
      LDFT_CUDA(xc_tile(dev.blas(),local_basis,k,primitives,xyz,tile.count,nullptr,
                        scratch,energy,block,coefficients,nocc));
      parallel_for(dev,i64(k)*k,[=] __device__(i64 i){
        potential[rows[i%k]+i64(rows[i/k])*n]+=block[i];
      });
    }
    if(emulated)dev.end_gemm();
  }
}
}

