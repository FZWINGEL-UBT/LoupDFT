#include "molecular_grid.hpp"
#include "operators/molecular_wb97m.hpp"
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
__global__ void evaluate(int n,int ng,const double* points,const double* a,const double* da,
                         double* b,double* e_total){
  int g=blockIdx.x,t=threadIdx.x;
  long long stride=static_cast<long long>(n)*ng;
  long long base=static_cast<long long>(g)*n;
  __shared__ double sums[5][128];
  for(int k=0;k<5;++k) sums[k][t]=0;
  for(int i=t;i<n;i+=blockDim.x){
    auto ix=base+i;
    sums[0][t]+=a[ix]*da[ix];
    for(int k=0;k<3;++k){
      auto d=(k+1)*stride+ix;
      sums[k+1][t]+=2*a[d]*da[ix];
      sums[4][t]+=.5*a[d]*da[d];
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
    wb97m(sums[0][0],sigma,sums[4][0],e,vr,vs,vt);
    double weight=points[4*g+3];
    atomicAdd(e_total,weight*e);
    deriv[0]=weight*vr;
    for(int k=1;k<=3;++k) deriv[k]=2*weight*vs*sums[k][0];
    deriv[4]=.5*weight*vt;
  }
  __syncthreads();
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
gpuError_t xc_tile(gpublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
                    const double* points,int ng,const double* den,double* scratch,double* energy,double* v){
  if(n<=0 || ng<=0 || ng>2147483647/4) return gpuErrorInvalidValue;
  gpuStream_t stream;
  if(gpublasGetStream(blas,&stream)!=GPUBLAS_STATUS_SUCCESS) return gpuErrorInvalidResourceHandle;
  long long block=static_cast<long long>(n)*ng*4;
  double* a=scratch; double* da=a+block; double* b=da+block;
  values<<<dim3((n+31)/32,(ng+3)/4),dim3(32,4),0,stream>>>(basis,p,n,points,ng,a);
  auto err=gpuGetLastError();
  if(err!=gpuSuccess) return err;
  const double one=1,zero=0;
  if(gpublasDgemm(blas,GPUBLAS_OP_N,GPUBLAS_OP_N,n,4*ng,n,&one,den,n,a,n,&zero,da,n)!=GPUBLAS_STATUS_SUCCESS)
    return gpuErrorUnknown;
  evaluate<<<ng,128,0,stream>>>(n,ng,points,a,da,b,energy);
  err=gpuGetLastError();
  if(err!=gpuSuccess) return err;
  if(gpublasDgemm(blas,GPUBLAS_OP_N,GPUBLAS_OP_T,n,n,4*ng,&one,a,n,b,n,&one,v,n)!=GPUBLAS_STATUS_SUCCESS)
    return gpuErrorUnknown;
  return gpuSuccess;
}
}
