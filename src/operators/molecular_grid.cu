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
                         double* b,double* e_total,double* point_data=nullptr){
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
    if(point_data){for(int k=0;k<5;++k)point_data[6*g+k]=deriv[k];point_data[6*g+5]=weight*e;}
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
    atomicAdd(grad+3*ao_owner[i]+x,-force);atomicAdd(grad+3*grid_owner[g]+x,force);
  }
}
__device__ double switch_fn(double mu,double& derivative){
  mu=fmin(1.,fmax(-1.,mu));derivative=-.5;
  for(int k=0;k<3;++k){derivative*=1.5*(1-mu*mu);mu=.5*(3-mu*mu)*mu;}
  return .5*(1-mu);
}
__global__ void partition_force(const Nucleus* atoms,int nat,const double* points,const int* owner,
                                const double* data,double* grad){
  int g=blockIdx.x;double we=data[6*g+5];if(we==0)return;
  extern __shared__ double work[];double* radii=work,*part=work+nat;
  __shared__ double sum;int t=threadIdx.x;
  if(t==0)sum=0;
  for(int i=t;i<nat;i+=blockDim.x){
    double r2=0;for(int k=0;k<3;++k){double x=points[4*g+k]-atoms[i].center[k];r2+=x*x;}
    radii[i]=sqrt(r2);
  }
  __syncthreads();
  for(int i=t;i<nat;i+=blockDim.x){
    double p=1;
    for(int j=0;j<nat && p!=0;++j)if(i!=j){
      double rr=0;for(int k=0;k<3;++k){double x=atoms[i].center[k]-atoms[j].center[k];rr+=x*x;}
      double ds;p*=switch_fn((radii[i]-radii[j])/sqrt(rr),ds);
    }
    part[i]=p;atomicAdd(&sum,p);
  }
  __syncthreads();
  for(int i=t;i<nat;i+=blockDim.x)if(i!=owner[g]){
    double dg[3]={},wi=part[i]/sum;
    for(int j=0;j<nat;++j)if(i!=j){
      double dist[3],rr=0;for(int k=0;k<3;++k){dist[k]=atoms[i].center[k]-atoms[j].center[k];rr+=dist[k]*dist[k];}
      double inv=rsqrt(rr),mu=(radii[i]-radii[j])*inv,ds;
      double s=switch_fn(mu,ds);
      if(s<=0 || s>=1 || ds==0)continue;
      double coeff=we*ds*((-wi)/s-((j==owner[g]?1.:0.)-part[j]/sum)/(1-s));
      for(int k=0;k<3;++k){
        double ui=radii[i]>0?(points[4*g+k]-atoms[i].center[k])/radii[i]:0;
        dg[k]-=coeff*(ui+mu*dist[k]*inv)*inv;
      }
    }
    for(int k=0;k<3;++k){atomicAdd(grad+3*i+k,dg[k]);atomicAdd(grad+3*owner[g]+k,-dg[k]);}
  }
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
cudaError_t xc_force_tile(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad){
  cudaStream_t stream;if(cublasGetStream(blas,&stream)!=CUBLAS_STATUS_SUCCESS)return cudaErrorInvalidResourceHandle;
  long long size=static_cast<long long>(n)*ng*4;
  double *a=scratch,*da=a+size,*b=da+size,*data=b+size;
  values<<<dim3((n+31)/32,(ng+3)/4),dim3(32,4),0,stream>>>(basis,p,n,points,ng,a);
  auto err=occupied_density(blas,n,no,ng,occ,a,b,da);if(err!=cudaSuccess)return err;
  evaluate<<<ng,128,0,stream>>>(n,ng,points,a,da,b,energy,data);
  orbital_grid_force<<<dim3((n+127)/128,ng),128,0,stream>>>(basis,p,n,points,ng,ao_owner,grid_owner,a,da,data,grad);
  partition_force<<<ng,128,2*nat*sizeof(double),stream>>>(atoms,nat,points,grid_owner,data,grad);
  return cudaGetLastError();
}
cudaError_t xc_tile(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
                    const double* points,int ng,const double* den,double* scratch,double* energy,double* v,
                    const double* occupied,int nocc){
  if(n<=0 || ng<=0 || ng>2147483647/4) return cudaErrorInvalidValue;
  cudaStream_t stream;
  if(cublasGetStream(blas,&stream)!=CUBLAS_STATUS_SUCCESS) return cudaErrorInvalidResourceHandle;
  long long block=static_cast<long long>(n)*ng*4;
  double* a=scratch; double* da=a+block; double* b=da+block;
  values<<<dim3((n+31)/32,(ng+3)/4),dim3(32,4),0,stream>>>(basis,p,n,points,ng,a);
  auto err=cudaGetLastError();
  if(err!=cudaSuccess) return err;
  const double one=1,zero=0;
  if(occupied){auto status=occupied_density(blas,n,nocc,ng,occupied,a,b,da);if(status!=cudaSuccess)return status;}
  else if(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,4*ng,n,&one,den,n,a,n,&zero,da,n)!=CUBLAS_STATUS_SUCCESS)
    return cudaErrorUnknown;
  evaluate<<<ng,128,0,stream>>>(n,ng,points,a,da,b,energy);
  err=cudaGetLastError();
  if(err!=cudaSuccess) return err;
  if(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_T,n,n,4*ng,&one,a,n,b,n,&one,v,n)!=CUBLAS_STATUS_SUCCESS)
    return cudaErrorUnknown;
  return cudaSuccess;
}
}
