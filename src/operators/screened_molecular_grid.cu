#include "crystal/molecular_becke.hpp"
#include "crystal/molecular_level3.hpp"
#include "screened_molecular_grid.hpp"
#include "molecular_grid.hpp"
#include "core/parallel_for.cuh"
#include <cstdlib>
#include <cstring>

namespace ldft::molecular {
void screened_xc_grid(Device& dev,const GridTiles& tiles,const int* indices,
                      const Gaussian* basis,int n,const Primitive* primitives,const double* points,
                      const double* occupied,int nocc,double* energy,double* potential,
                      const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,double* gradient,bool polish){
  screened_xc_grid_anchor(dev,tiles,indices,basis,n,primitives,points,occupied,nocc,energy,potential,atoms,nat,ao_owner,grid_owner,gradient,polish,nullptr,nullptr);
}
void screened_xc_grid_anchor(Device& dev,const GridTiles& tiles,const int* indices,
                      const Gaussian* basis,int n,const Primitive* primitives,const double* points,
                      const double* occupied,int nocc,double* energy,double* potential,
                      const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,double* gradient,bool polish,double* save_weights,const double* base_weights){
  screened_xc_grid_anchor(dev,tiles,indices,basis,n,primitives,points,occupied,nocc,energy,potential,
                          atoms,nat,ao_owner,grid_owner,gradient,polish,save_weights,base_weights,false);
}
void screened_xc_grid_anchor(Device& dev,const GridTiles& tiles,const int* indices,
                      const Gaussian* basis,int n,const Primitive* primitives,const double* points,
                      const double* occupied,int nocc,double* energy,double* potential,
                      const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,double* gradient,bool polish,double* save_weights,const double* base_weights,bool occupied_action){
  if(!tiles.largest)return;
  ArenaScope scope(dev.arena());auto& ar=dev.arena();
  int cap=tiles.largest;
  auto* local_basis=ar.alloc<Gaussian>(cap);
  auto* coefficients=ar.alloc<double>(i64(cap)*nocc);
  auto* local_owner=gradient?ar.alloc<int>(cap):nullptr;
  const char* mode=std::getenv("LOUPDFT_MOLECULAR_XC_MATRIX");
  const bool projected=mode && std::strcmp(mode,"projected")==0;
  const bool mixed=mode && (std::strcmp(mode,"mixed")==0 || std::strcmp(mode,"anchored")==0 || projected);
  const bool single=!occupied_action && mode && (std::strcmp(mode,"fp32")==0 || (mixed && (!polish || base_weights)));
  LDFT_REQUIRE(!mode || mixed || single || std::strcmp(mode,"fp64")==0,"XC matrix precision must be fp32, mixed or fp64");
  auto* block=gradient || single?nullptr:ar.alloc<double>(i64(cap)*(occupied_action?nocc:cap));
  auto* single_block=(!gradient && single)?ar.alloc<float>(i64(cap)*cap):nullptr;
  // The occupied projection can be wider than the retained AO set on a far-field tile.
  auto* scratch=ar.alloc<double>(128LL*(8*cap+4*std::max(cap,nocc)+6));
  const char* force_precision=std::getenv("LOUPDFT_MOLECULAR_XC_FORCE_ORBITALS");
  float* force_work=gradient && force_precision && std::strcmp(force_precision,"fp32")==0
      ?ar.alloc<float>(i64(cap)*nocc+512LL*(2LL*cap+nocc)):nullptr;
  const char* triangle_mode=std::getenv("LOUPDFT_MOLECULAR_XC_TRIANGLE");
  const bool triangle=triangle_mode && std::strcmp(triangle_mode,"1")==0 && block && !occupied_action;
  const char* cache_mode=std::getenv("LOUPDFT_MOLECULAR_PARTITION_CACHE");
  const bool adjusted=gradient && level3_grid_requested();
  double2* pairs=nullptr;
  const bool bounded=cache_mode && std::strcmp(cache_mode,"bounded")==0 && nat<=1024;
  const bool compact=bounded || (cache_mode && std::strcmp(cache_mode,"compact")==0 && nat<=1024);
  if(gradient && cache_mode && (std::strcmp(cache_mode,"1")==0 || compact)){
    pairs=ar.alloc<double2>(i64(nat)*nat);
    parallel_for(dev,i64(nat)*nat,[=] __device__(i64 index){
      int i=index/nat,j=index%nat;
      double rr=0.;for(int k=0;k<3;++k){double v=atoms[i].center[k]-atoms[j].center[k];rr+=v*v;}
      pairs[compact?i64(j)*nat+i:index]=make_double2(i==j?0.:rsqrt(rr),adjusted?treutler_adjustment(atoms[i].charge,atoms[j].charge):0.);
    });
    if(bounded){
      dev.zero(pairs,sizeof(double2));
      parallel_for(dev,i64(nat)*nat,[=] __device__(i64 i){
        if(i%nat==0 && i!=0){
          double inv=0.;
          for(int j=0;j<nat;++j)inv=fmax(inv,pairs[i+j].x);
          atomicMax(reinterpret_cast<unsigned long long*>(&pairs[0].x),__double_as_longlong(inv));
        }
      });
    }
  }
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
    const bool emulated=!force_work && dev.begin_gemm(4.*tile.count*k*(gradient?nocc:k));
    if(gradient){
      LDFT_CUDA(xc_force_tile_cached(dev.blas(),local_basis,k,primitives,atoms,nat,local_owner,
                  grid_owner+tile.point,xyz,tile.count,coefficients,nocc,scratch,energy,gradient,pairs,adjusted,compact,bounded,force_work));
    }else{
      if(block && !triangle && !occupied_action)dev.zero(block,i64(k)*k*sizeof(double));
      LDFT_CUDA(xc_tile_anchor(dev.blas(),local_basis,k,primitives,xyz,tile.count,nullptr,
                        scratch,energy,block,coefficients,nocc,single_block,
                        save_weights?save_weights+5LL*tile.point:nullptr,base_weights?base_weights+5LL*tile.point:nullptr,triangle,occupied_action));
      if(occupied_action){
        parallel_for(dev,i64(k)*nocc,[=] __device__(i64 i){
          potential[rows[i%k]+i64(i/k)*n]+=block[i];
        });
      }else parallel_for(dev,i64(k)*k,[=] __device__(i64 i){
        const int row=i%k,col=i/k;
        const i64 source=triangle && row<col?col+i64(row)*k:i;
        potential[rows[row]+i64(rows[col])*n]+=single_block?double(single_block[i]):block[source];
      });
    }
    if(emulated)dev.end_gemm();
  }
}
}

