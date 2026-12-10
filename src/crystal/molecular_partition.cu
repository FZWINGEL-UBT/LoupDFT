#include "molecular_setup.hpp"
#include "molecular_level3.hpp"
#include "molecular_becke.hpp"
#include "molecular_pruned_angles.hpp"

#include "core/device.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace ldft::molecular {
namespace {


// Match the scaled norm and rounding used by the host std::hypot(x,y,z).
__device__ double radius(const Nucleus& atom,const double* pos){
  double x=fabs(pos[0]-atom.center[0]),y=fabs(pos[1]-atom.center[1]),z=fabs(pos[2]-atom.center[2]);
  const double scale=fmax(x,fmax(y,z));
  if(scale==0.)return 0.;
  x/=scale;y/=scale;z/=scale;
  return scale*sqrt(__dadd_rn(__dadd_rn(x*x,y*y),z*z));
}

struct PartitionPair {double distance,inverse,adjustment;};
__global__ void build_pairs(const Nucleus* atoms,int n,const double* distances,PartitionPair* cache){
  const int idx=blockIdx.x*blockDim.x+threadIdx.x;
  if(idx>=n*n)return;
  const int i=idx%n,j=idx/n;
  const double d=distances[idx];
  cache[idx]={d,i==j?0.:1./d,treutler_adjustment(atoms[i].charge,atoms[j].charge)};
}
template<bool cached=false> __global__ void partition_points(const Nucleus* atoms,int n,const double* distances,double* points,int directions,int fixed_owner=-1,const PartitionPair* cache=nullptr){
  extern __shared__ double scratch[];
  double* radii=scratch;
  double* partition=scratch+n;
  const int point=blockIdx.x,owner=fixed_owner>=0?fixed_owner:point/directions;
  double* pos=points+4LL*point;
  for(int i=threadIdx.x;i<n;i+=blockDim.x)radii[i]=radius(atoms[i],pos);
  __syncthreads();
  for(int i=threadIdx.x;i<n;i+=blockDim.x){
    double product=1.;
    for(int j=0;j<n && product!=0.;++j){
      if(i==j)continue;
      double delta=radii[i]-radii[j],mu;
      if constexpr(cached){
        const auto pair=cache[j*n+i];
        const double q=delta*pair.inverse;
        // Correct reciprocal multiplication at near-saturated Becke switches.
        mu=fmin(1.,fmax(-1.,__fma_rn(__fma_rn(-q,pair.distance,delta),pair.inverse,q)));
        mu+=pair.adjustment*(1.-mu*mu);
      }else{
        mu=fmin(1.,fmax(-1.,delta/distances[j*n+i]));
        if(fixed_owner>=0)mu+=treutler_adjustment(atoms[i].charge,atoms[j].charge)*(1.-mu*mu);
      }
      // Round the final switch before computing 1-mu. Fusing the subtraction
      // retains spurious tiny weights where the host switch saturates at one.
      for(int p=0;p<3;++p)mu=__dmul_rn(.5*__dsub_rn(3.,mu*mu),mu);
      product*=.5*(1.-mu);
    }
    partition[i]=product;
  }
  __syncthreads();
  if(threadIdx.x==0){
    if(partition[owner]==0.){pos[3]=-INFINITY;return;}
    double sum=0.;
    for(int i=0;i<n;++i)sum+=partition[i];
    pos[3]=pos[3]*partition[owner]/sum;
  }
}
}

static void device_grid(GaussianMolecule& mol,int nr,bool seed_grid){
  const int n=mol.nuclei.size();
  std::vector<double> distances(size_t(n)*n),points(size_t(n)*434*4);
  for(int i=0;i<n;++i)for(int j=0;j<i;++j){
    auto a=mol.nuclei[i].center,b=mol.nuclei[j].center;
    distances[j*n+i]=distances[i*n+j]=std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
  }
  const bool level3=!seed_grid && level3_grid_requested();
  const char* mode=std::getenv("LOUPDFT_MOLECULAR_GRID_PAIR_CACHE");
  const bool cached=level3 && (!mode || std::strcmp(mode,"1")==0);
  if(level3)points.resize(4*75*302);
  Device dev((4ULL<<20)+n*sizeof(Nucleus)+(points.size()+distances.size())*sizeof(double)+(cached?distances.size()*sizeof(PartitionPair):0));
  auto* atoms=dev.arena().alloc<Nucleus>(n);
  auto* dist=dev.arena().alloc<double>(distances.size());
  auto* shell=dev.arena().alloc<double>(points.size());
  dev.upload(atoms,mol.nuclei.data(),n*sizeof(Nucleus));
  dev.upload(dist,distances.data(),distances.size()*sizeof(double));
  PartitionPair* cache=nullptr;
  if(cached){
    cache=dev.arena().alloc<PartitionPair>(distances.size());
    build_pairs<<<(distances.size()+127)/128,128,0,dev.stream()>>>(atoms,n,dist,cache);
    LDFT_CUDA(cudaGetLastError());
  }
  if(level3){
    for(int owner=0;owner<n;++owner){
      const auto& atom=mol.nuclei[owner];
      auto local=level3_atom_points(atom.charge);
      const int count=local.size()/4;
      for(int k=0;k<count;++k)for(int axis=0;axis<3;++axis)local[4*k+axis]+=atom.center[axis];
      dev.upload(shell,local.data(),local.size()*sizeof(double));
      const int threads=std::min(256,32*((n+31)/32));
      if(cached)partition_points<true><<<count,threads,2*n*sizeof(double),dev.stream()>>>(atoms,n,dist,shell,1,owner,cache);
      else partition_points<false><<<count,threads,2*n*sizeof(double),dev.stream()>>>(atoms,n,dist,shell,1,owner);
      LDFT_CUDA(cudaGetLastError());
      dev.download(local.data(),shell,local.size()*sizeof(double));
      for(int k=0;k<count;++k)if(local[4*k+3]!=-INFINITY){
        mol.points_xyzw.insert(mol.points_xyzw.end(),local.data()+4*k,local.data()+4*k+4);
        mol.grid_owner.push_back(owner);
      }
    }
    return;
  }
  for(int ir=0;ir<nr;++ir){
    const auto [r,wr]=radial_shell(ir,nr);
    const auto [angles,directions]=seed_grid?std::pair<const double*,int>{data::angular50,50}:angular_shell(ir,nr);
    const int count=n*directions;
    for(int i=0;i<count;++i){
      const double* dir=angles+4*(i%directions);
      const auto& atom=mol.nuclei[i/directions];
      for(int axis=0;axis<3;++axis)points[4*i+axis]=atom.center[axis]+r*dir[axis];
      points[4*i+3]=wr*dir[3];
    }
    dev.upload(shell,points.data(),size_t(count)*4*sizeof(double));
    partition_points<false><<<count,std::min(256,32*((n+31)/32)),2*n*sizeof(double),dev.stream()>>>(atoms,n,dist,shell,directions);
    LDFT_CUDA(cudaGetLastError());
    dev.download(points.data(),shell,size_t(count)*4*sizeof(double));
    for(int i=0;i<count;++i)if(points[4*i+3]!=-INFINITY){
      mol.points_xyzw.insert(mol.points_xyzw.end(),points.data()+4*i,points.data()+4*i+4);
      mol.grid_owner.push_back(i/directions);
    }
  }
}
void build_device_grid(GaussianMolecule& m,int nr){device_grid(m,nr,false);}
void build_device_seed_grid(GaussianMolecule& m,int nr){device_grid(m,nr,true);}
}
