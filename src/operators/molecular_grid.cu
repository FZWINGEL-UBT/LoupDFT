#include "crystal/molecular_becke.hpp"
#include "crystal/molecular_level3.hpp"
#include "molecular_grid.hpp"
#include "operators/molecular_wb97m.hpp"
#include "operators/xc_functional.hpp"
#include <cmath>
namespace ldft::molecular {
namespace {
__device__ double powi(double r,int l){
  double z=1;
  for(int i=0;i<l;++i) z*=r;
  return z;
}
__global__ void values(const Gaussian* basis,const Primitive* ps,int n,const double* points,
                       int ng,double* a) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  int g=blockIdx.y*blockDim.y+threadIdx.y;
  if(i>=n || g>=ng) return;
  Gaussian b=basis[i];
  double offset[3],m[3],r2=0;
  for(int k=0;k<3;++k) {
    offset[k]=points[4*g+k]-b.center[k];
    m[k]=powi(offset[k],b.power[k]);
    r2+=offset[k]*offset[k];
  }
  double radial=0,dr=0;
  for(int j=b.first;j<b.first+b.count;++j){
    double z=ps[j].coefficient*exp(-ps[j].exponent*r2);
    radial+=z; dr-=2*ps[j].exponent*z;
  }
  double poly=m[0]*m[1]*m[2];
  long long stride=static_cast<long long>(n)*ng,idx=static_cast<long long>(g)*n+i;
  a[idx]=poly*radial;
  for(int k=0;k<3;++k){
    int l=b.power[k];
    double dm=l ? l*powi(offset[k],l-1)*m[(k+1)%3]*m[(k+2)%3] : 0;
    a[(k+1)*stride+idx]=radial*dm+poly*dr*offset[k];
  }
}
// For each point, a = [phi, d_x phi, d_y phi, d_z phi], da = D*a.
template<bool orbital_density=false,bool seed_pbe=false>
__global__ void evaluate(int n,int ng,const double* points,const double* a,const double* da,
                         double* b,double* e_total,double* point_data=nullptr,int nocc=0,double* save_weights=nullptr,const double* base_weights=nullptr){
  int g=blockIdx.x,t=threadIdx.x;
  long long stride=static_cast<long long>(n)*ng;
  long long base=static_cast<long long>(g)*n;
  __shared__ double sums[5][128];
  for(int k=0;k<5;++k) sums[k][t]=0;
  const int width=orbital_density?nocc:n;
  const auto field=orbital_density?da:a;
  for(int i=t;i<width;i+=blockDim.x){
    const auto ix=static_cast<long long>(g)*width+i;
    const double charge=(orbital_density?2.:1.)*da[ix];
    sums[0][t]+=field[ix]*charge;
    for(int k=0;k<3;++k){
      auto d=static_cast<long long>(k+1)*width*ng+ix;
      sums[k+1][t]+=2*field[d]*charge;
      sums[4][t]+=(orbital_density?1.:.5)*field[d]*da[d];
    }
  }
  __syncthreads();
  for(int step=64;step;step/=2){
    if(t<step) for(int k=0;k<5;++k) sums[k][t]+=sums[k][t+step];
    __syncthreads();
  }
  __shared__ double deriv[5];
  if(t==0){
    double sigma=0;
    for(int k=1;k<=3;++k) sigma+=sums[k][0]*sums[k][0];
    double e,vr,vs,vt;
    if constexpr(seed_pbe){
      const auto p=xc_point_unpolarised(kXcPbe,sums[0][0],sigma);
      e=p.e;vr=p.vra;vs=(2*p.vsaa+p.vsab)*.25;vt=0.;
    }else wb97m(sums[0][0],sigma,sums[4][0],e,vr,vs,vt);
    double weight=points[4*g+3];
    atomicAdd(e_total,weight*e);
    deriv[0]=weight*vr;
    for(int k=1;k<=3;++k) deriv[k]=2*weight*vs*sums[k][0];
    deriv[4]=.5*weight*vt;
    for(int k=0;k<5;++k){
      if(save_weights)save_weights[5*g+k]=deriv[k];
      if(base_weights)deriv[k]-=base_weights[5*g+k];
    }
    if(point_data){for(int k=0;k<5;++k)point_data[6*g+k]=deriv[k];point_data[6*g+5]=weight*e;}
  }
  __syncthreads();
  if(!b)return;
  for(int i=t;i<n;i+=blockDim.x){
    auto ix=base+i;
    double local=deriv[0]*a[ix];
    for(int k=1;k<=3;++k){
      auto d=k*stride+ix;
      local+=deriv[k]*a[d];
      b[d]=deriv[k]*a[ix]+deriv[4]*a[d];
    }
    b[ix]=local;
  }
}
}
namespace {
__global__ void orbital_grid_force(const Gaussian* basis,const Primitive* ps,int n,const double* points,
                     int ng,const int* ao_owner,const int* grid_owner,const double* a,const double* da,
                     const double* data,double* grad){
  int i=blockIdx.x*blockDim.x+threadIdx.x,g=blockIdx.y;
  if(i>=n || g>=ng || ao_owner[i]==grid_owner[g])return;
  auto b=basis[i]; double r[3],v[3][3]{},r2=0;
  for(int k=0;k<3;++k){
    r[k]=points[4*g+k]-b.center[k];r2+=r[k]*r[k];int l=b.power[k];
    v[k][0]=powi(r[k],l);
    if(l)v[k][1]=l*powi(r[k],l-1);
    if(l>1)v[k][2]=l*(l-1)*powi(r[k],l-2);
  }
  double radial=0,dr=0,drr=0;
  for(int u=b.first;u<b.first+b.count;++u){
    auto pr=ps[u];double x=pr.coefficient*exp(-pr.exponent*r2);
    radial+=x;dr-=2*pr.exponent*x;drr+=4*pr.exponent*pr.exponent*x;
  }
  double poly=v[0][0]*v[1][0]*v[2][0],dp[3];
  for(int k=0;k<3;++k)dp[k]=v[k][1]*v[(k+1)%3][0]*v[(k+2)%3][0];
  const double* dw=data+6*g;
  long long ix=static_cast<long long>(g)*n+i,stride=static_cast<long long>(n)*ng;
  // Adjacent Cartesian functions generally share a nucleus. Combine contiguous
  // lane contributions before updating the two atomic gradients for this point.
  const unsigned active=__activemask();
  const int lane=threadIdx.x&31;
  const unsigned peers=__match_any_sync(active,ao_owner[i]);
  const bool leader=lane==0 || !(peers & (1u<<((lane+31)&31)));
  const int first_gap=__ffs(~(peers>>lane));
  const int run=first_gap?first_gap-1:32-lane;
  double dphi=2*dw[0]*da[ix];
  for(int k=0;k<3;++k)dphi+=2*dw[1+k]*da[(k+1)*stride+ix];
  for(int x=0;x<3;++x){
    double force=dphi*a[(x+1)*stride+ix];
    for(int k=0;k<3;++k){
      double d2p=1;
      for(int u=0;u<3;++u)d2p*=v[u][(u==x)+(u==k)];
      double hess=d2p*radial+dr*(dp[k]*r[x]+dp[x]*r[k]+(k==x?poly:0))+drr*r[k]*r[x]*poly;
      force+=2*(dw[1+k]*da[ix]+dw[4]*da[(k+1)*stride+ix])*hess;
    }
    for(int offset=1;offset<32;offset*=2){
      const double other=__shfl_down_sync(active,force,offset);
      if(offset<run)force+=other;
    }
    if(leader){
      atomicAdd(grad+3*ao_owner[i]+x,-force);
      atomicAdd(grad+3*grid_owner[g]+x,force);
    }
  }
}
__device__ double switch_fn(double mu,double& derivative,double adjustment){
  mu=fmin(1.,fmax(-1.,mu));derivative=-.5*(1.-2.*adjustment*mu);
  mu+=adjustment*(1.-mu*mu);
  for(int k=0;k<3;++k){derivative*=1.5*(1-mu*mu);mu=.5*(3-mu*mu)*mu;}
  return .5*(1-mu);
}
template<bool compact> __global__ void partition_force(const Nucleus* atoms,int nat,const double* points,const int* owner,
                                const double* data,double* grad,bool level3,const double2* pairs,bool bounded=false){
  int g=blockIdx.x;double we=data[6*g+5];if(we==0)return;
  extern __shared__ double work[];double* radii=work,*part=work+nat;
  __shared__ double sum;
  __shared__ int used;
  int* active=reinterpret_cast<int*>(part+nat);
  int t=threadIdx.x;
  if(t==0){sum=0;used=0;}
  for(int i=t;i<nat;i+=blockDim.x){
    double r2=0;for(int k=0;k<3;++k){double x=points[4*g+k]-atoms[i].center[k];r2+=x*x;}
    radii[i]=sqrt(r2);
  }
  __syncthreads();
  for(int i=t;i<nat;i+=blockDim.x){
    double p=1;
    for(int j=0;j<nat && p!=0;++j)if(i!=j){
      double mu,adjustment;
      if(pairs){
        auto pair=pairs[compact?j*nat+i:i*nat+j];
        mu=(radii[i]-radii[j])*pair.x;adjustment=pair.y;
      }else{
        double rr=0;for(int k=0;k<3;++k){double x=atoms[i].center[k]-atoms[j].center[k];rr+=x*x;}
        mu=(radii[i]-radii[j])/sqrt(rr);
        adjustment=level3?treutler_adjustment(atoms[i].charge,atoms[j].charge):0.;
      }
      double ds;p*=switch_fn(mu,ds,adjustment);
    }
    part[i]=p;
    if constexpr(compact){
      if(!bounded && (p!=0. || i==owner[g]))active[atomicAdd(&used,1)]=i;
      if(p!=0.)atomicAdd(&sum,p);
    }else atomicAdd(&sum,p);
  }
  __syncthreads();
  // A nonzero switch and its complement are >= 2^-54. The derivative is
  // bounded by 3.375 and the Cartesian distance multiplier by 2/R.
  // Charge the entire owner sum (nat^2 terms) and up to INT_MAX grid points.
  // pairs[0].x stores max(1/R) on this path; no diagonal pair is evaluated.
  double tiny=0.;
  if(compact && bounded){
    const double budget=1e-11; // Ha/Bohr, per complete molecular gradient component
    tiny=fmin(1e-36,budget/(0x1p31*0x1p59*double(nat)*nat*fabs(we)*pairs[0].x));
    for(int i=t;i<nat;i+=blockDim.x)
      if(part[i]/sum>tiny || i==owner[g])active[atomicAdd(&used,1)]=i;
    __syncthreads();
  }
  double owner_delta[3]={};
  for(int i=t;i<nat;i+=blockDim.x)if(i!=owner[g]){
    double dg[3]={},wi=part[i]/sum;
    // For a zero partition, only nonzero partners and the owner can contribute.
    const bool sparse=compact && (bounded?wi<=tiny:part[i]==0.);
    const int partners=sparse?used:nat;
    for(int slot=0;slot<partners;++slot){
      int j=sparse?active[slot]:slot;
      if(i==j)continue;
      if(!compact && pairs && part[i]==0. && part[j]==0. && j!=owner[g])continue;
      double dist[3],rr=0;for(int k=0;k<3;++k){dist[k]=atoms[i].center[k]-atoms[j].center[k];rr+=dist[k]*dist[k];}
      double inv=pairs?pairs[compact?j*nat+i:i*nat+j].x:rsqrt(rr),mu=(radii[i]-radii[j])*inv,ds;
      double adjustment=pairs?pairs[compact?j*nat+i:i*nat+j].y:(level3?treutler_adjustment(atoms[i].charge,atoms[j].charge):0.);
      double s=switch_fn(mu,ds,adjustment);
      if(s<=0 || s>=1 || ds==0)continue;
      double coeff=we*ds*((-wi)/s-((j==owner[g]?1.:0.)-part[j]/sum)/(1-s));
      for(int k=0;k<3;++k){
        double ui=radii[i]>0?(points[4*g+k]-atoms[i].center[k])/radii[i]:0;
        dg[k]-=coeff*(ui+mu*dist[k]*inv)*inv;
      }
    }
    for(int k=0;k<3;++k){
      if(!compact || dg[k]!=0.)atomicAdd(grad+3*i+k,dg[k]);
      if constexpr(compact)owner_delta[k]-=dg[k];
      else atomicAdd(grad+3*owner[g]+k,-dg[k]);
    }
  }
  if constexpr(compact){
    for(int k=0;k<3;++k){
      double x=owner_delta[k];
      for(int offset=16;offset;offset>>=1)x+=__shfl_down_sync(0xffffffff,x,offset);
      if((t%32)==0 && x!=0.)atomicAdd(grad+3*owner[g]+k,x);
    }
  }
}
__global__ void to_single(const double* source,float* dest,i64 count){
  const i64 i=i64(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count)dest[i]=static_cast<float>(source[i]);
}
__global__ void to_double(const float* source,double* dest,i64 count){
  const i64 i=i64(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count)dest[i]=double(source[i]);
}
// Only the two occupied-orbital products change precision. Grid evaluation,
// XC derivatives, nuclear response and final gradient accumulation remain FP64.
cudaError_t single_occupied_density(cublasHandle_t blas,cudaStream_t stream,int n,int no,int ng,
                                    const double* c,const double* a,double* da,float* work){
  const int columns=4*ng;
  const i64 nc=i64(n)*no,fields=i64(n)*columns;
  auto* cf=work;auto* af=cf+nc;auto* projected=af+fields;auto* out=projected+i64(no)*columns;
  to_single<<<(nc+255)/256,256,0,stream>>>(c,cf,nc);
  to_single<<<(fields+255)/256,256,0,stream>>>(a,af,fields);
  const float one=1.f,two=2.f,zero=0.f;
  if(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,no,columns,n,&one,cf,CUDA_R_32F,n,af,CUDA_R_32F,n,
                   &zero,projected,CUDA_R_32F,no,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT)!=CUBLAS_STATUS_SUCCESS ||
     cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,columns,no,&two,cf,CUDA_R_32F,n,projected,CUDA_R_32F,no,
                   &zero,out,CUDA_R_32F,n,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT)!=CUBLAS_STATUS_SUCCESS)
    return cudaErrorUnknown;
  to_double<<<(fields+255)/256,256,0,stream>>>(out,da,fields);
  return cudaGetLastError();
}
cudaError_t occupied_density(cublasHandle_t blas,int n,int no,int ng,const double* c,const double* a,
                             double* tmp,double* da){
  const double one=1,two=2,zero=0;
  if(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,no,4*ng,n,&one,c,n,a,n,&zero,tmp,no)!=CUBLAS_STATUS_SUCCESS ||
     cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,4*ng,no,&two,c,n,tmp,no,&zero,da,n)!=CUBLAS_STATUS_SUCCESS)
    return cudaErrorUnknown;
  return cudaSuccess;
}
}
cudaError_t pbe_seed_tile(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* ps,
                          const double* points,int ng,const double* density,double* scratch,double* energy,double* v){
  cudaStream_t stream;
  if(cublasGetStream(blas,&stream)!=CUBLAS_STATUS_SUCCESS)return cudaErrorInvalidResourceHandle;
  const i64 block=i64(n)*ng*4;
  auto* a=scratch;auto* da=a+block;auto* b=da+block;
  values<<<dim3((n+31)/32,(ng+3)/4),dim3(32,4),0,stream>>>(basis,ps,n,points,ng,a);
  const double one=1.,zero=0.;
  if(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,4*ng,n,&one,density,n,a,n,&zero,da,n)!=CUBLAS_STATUS_SUCCESS)
    return cudaErrorUnknown;
  evaluate<false,true><<<ng,128,0,stream>>>(n,ng,points,a,da,b,energy);
  if(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_T,n,n,4*ng,&one,a,n,b,n,&one,v,n)!=CUBLAS_STATUS_SUCCESS)
    return cudaErrorUnknown;
  return cudaGetLastError();
}
cudaError_t xc_force_tile(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad){
  return xc_force_tile_cached(blas,basis,n,p,atoms,nat,ao_owner,grid_owner,points,ng,occ,no,scratch,energy,grad,nullptr,level3_grid_requested());
}
cudaError_t xc_force_tile_cached(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad,const double2* pairs,bool adjusted){
  return xc_force_tile_cached(blas,basis,n,p,atoms,nat,ao_owner,grid_owner,points,ng,occ,no,scratch,energy,grad,pairs,adjusted,false,false);
}
cudaError_t xc_force_tile_cached(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad,const double2* pairs,bool adjusted,bool compact,bool bounded){
  return xc_force_tile_cached(blas,basis,n,p,atoms,nat,ao_owner,grid_owner,points,ng,occ,no,scratch,energy,grad,pairs,adjusted,compact,bounded,nullptr);
}
cudaError_t xc_force_tile_cached(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad,const double2* pairs,bool adjusted,bool compact,bool bounded,float* work){
  cudaStream_t stream;if(cublasGetStream(blas,&stream)!=CUBLAS_STATUS_SUCCESS)return cudaErrorInvalidResourceHandle;
  long long size=static_cast<long long>(n)*ng*4;
  double *a=scratch,*da=a+size,*b=da+size,*data=b+size;
  values<<<dim3((n+31)/32,(ng+3)/4),dim3(32,4),0,stream>>>(basis,p,n,points,ng,a);
  auto err=work?single_occupied_density(blas,stream,n,no,ng,occ,a,da,work):occupied_density(blas,n,no,ng,occ,a,b,da);
  if(err!=cudaSuccess)return err;
  evaluate<<<ng,128,0,stream>>>(n,ng,points,a,da,nullptr,energy,data);
  orbital_grid_force<<<dim3((n+127)/128,ng),128,0,stream>>>(basis,p,n,points,ng,ao_owner,grid_owner,a,da,data,grad);
  if(compact)partition_force<true><<<ng,128,nat*(2*sizeof(double)+sizeof(int)),stream>>>(atoms,nat,points,grid_owner,data,grad,adjusted,pairs,bounded);
  else partition_force<false><<<ng,128,2*nat*sizeof(double),stream>>>(atoms,nat,points,grid_owner,data,grad,adjusted,pairs);
  return cudaGetLastError();
}
__global__ void convert_xc_fields(int count,const double* a,const double* b,float* out){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<count){out[i]=static_cast<float>(a[i]);out[count+i]=static_cast<float>(b[i]);}
}

cudaError_t xc_tile(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
                    const double* points,int ng,const double* den,double* scratch,double* energy,double* v,
                    const double* occupied,int nocc,float* single_potential){
  return xc_tile_anchor(blas,basis,n,p,points,ng,den,scratch,energy,v,occupied,nocc,single_potential,nullptr,nullptr);
}
cudaError_t xc_tile_anchor(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
                    const double* points,int ng,const double* den,double* scratch,double* energy,double* v,
                    const double* occupied,int nocc,float* single_potential,double* save_weights,const double* base_weights,bool lower_only){
  return xc_tile_anchor(blas,basis,n,p,points,ng,den,scratch,energy,v,occupied,nocc,single_potential,
                        save_weights,base_weights,lower_only,false);
}
cudaError_t xc_tile_anchor(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
                    const double* points,int ng,const double* den,double* scratch,double* energy,double* v,
                    const double* occupied,int nocc,float* single_potential,double* save_weights,const double* base_weights,bool lower_only,bool occupied_action){
  if(n<=0 || ng<=0 || ng>2147483647/4) return cudaErrorInvalidValue;
  cudaStream_t stream;
  if(cublasGetStream(blas,&stream)!=CUBLAS_STATUS_SUCCESS) return cudaErrorInvalidResourceHandle;
  long long block=static_cast<long long>(n)*ng*4;
  double* a=scratch; double* da=a+block; double* b=da+block;
  values<<<dim3((n+31)/32,(ng+3)/4),dim3(32,4),0,stream>>>(basis,p,n,points,ng,a);
  auto err=cudaGetLastError();
  if(err!=cudaSuccess) return err;
  const double one=1,zero=0;
  if(occupied){
    // Build rho, its gradient, and tau from the occupied orbitals at each point.
    // This avoids projecting the four orbital fields back to every AO.
    if(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,nocc,4*ng,n,&one,occupied,n,a,n,&zero,b,nocc)!=CUBLAS_STATUS_SUCCESS)
      return cudaErrorUnknown;
    evaluate<true><<<ng,128,0,stream>>>(n,ng,points,a,b,da,energy,nullptr,nocc,save_weights,base_weights);
    b=da;
  }else{
    if(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,4*ng,n,&one,den,n,a,n,&zero,da,n)!=CUBLAS_STATUS_SUCCESS)
      return cudaErrorUnknown;
    evaluate<<<ng,128,0,stream>>>(n,ng,points,a,da,b,energy);
  }
  err=cudaGetLastError();
  if(err!=cudaSuccess) return err;
  if(occupied_action){
    if(!occupied || single_potential)return cudaErrorInvalidValue;
    // B=A W and W is symmetric. Reuse C^T A, still live after evaluation,
    // to obtain the exact occupied action (A W A^T) C.
    const double* orbitals=scratch+2*block;
    auto status=cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_T,n,nocc,4*ng,&one,
                            b,n,orbitals,nocc,&zero,v,n);
    return status==CUBLAS_STATUS_SUCCESS?cudaSuccess:cudaErrorUnknown;
  }
  if(single_potential){
    if(!occupied || block>INT32_MAX/2)return cudaErrorInvalidValue;
    // The orbital projection workspace is dead after density evaluation.
    auto* fields=reinterpret_cast<float*>(scratch+2*block);
    convert_xc_fields<<<(block+255)/256,256,0,stream>>>(int(block),a,b,fields);
    const float single_one=1.f,single_zero=0.f;
    if(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_T,n,n,4*ng,&single_one,fields,CUDA_R_32F,n,
                    fields+block,CUDA_R_32F,n,&single_zero,single_potential,CUDA_R_32F,n,
                    CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT)!=CUBLAS_STATUS_SUCCESS)
      return cudaErrorUnknown;
    return cudaGetLastError();
  }
  // Each point contributes A W A^T, with symmetric 4x4 W even for weight differences.
  // The screened caller scatters both halves from this lower triangle.
  if(lower_only){
    auto status=cublasDsyrkx(blas,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,n,4*ng,
                            &one,a,n,b,n,&zero,v,n);
    return status==CUBLAS_STATUS_SUCCESS?cudaSuccess:cudaErrorUnknown;
  }
  if(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_T,n,n,4*ng,&one,a,n,b,n,&one,v,n)!=CUBLAS_STATUS_SUCCESS)
    return cudaErrorUnknown;
  return cudaSuccess;
}
}
