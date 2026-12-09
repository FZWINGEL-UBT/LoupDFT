#include "molecular_scf.hpp"
#include "operators/molecular_grid.hpp"
#include "core/parallel_for.cuh"
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cmath>
#include <vector>
namespace ldft::molecular {
namespace {
void gemm(Device& dev,bool ta,bool tb,int m,int n,int k,double scale,const double* a,int lda,
          const double* b,int ldb,double* c,int ldc) {
  const double zero=0;
  LDFT_LIB("cublasDgemm",cublasDgemm(dev.blas(),ta?CUBLAS_OP_T:CUBLAS_OP_N,tb?CUBLAS_OP_T:CUBLAS_OP_N,
                                      m,n,k,&scale,a,lda,b,ldb,&zero,c,ldc));
}
void jk_build(Device& dev,const MoleculeView& m,const double* d,Quartet* queue,
              std::vector<Quartet>& qs,double* j,double* k) {
  int n=m.ncart;
  dev.zero(j,sizeof(double)*n*n);
  dev.zero(k,sizeof(double)*n*n);
  auto flush=[&](){
    if(qs.empty()) return;
    dev.upload(queue,qs.data(),qs.size()*sizeof(Quartet));
    LDFT_CUDA(direct_jk(dev.stream(),m.basis,m.primitives,queue,qs.size(),d,n,.3,.15,1.,j,k));
    qs.clear();
  };
  for(int a=0;a<n;++a) for(int b=0;b<=a;++b)
    for(int c=0;c<=a;++c) for(int e=0;e<=(a==c?b:c);++e){
      qs.push_back({a,b,c,e});
      if(qs.size()==qs.capacity()) flush();
    }
  flush();
}
}
MolecularScfResult molecular_scf(Device& dev,const MoleculeView& m,double* d,double* weighted,
                                 int max_iter,double dtol,double etol){
  const int n=m.ncart,h=m.nsph,occ=m.nocc;
  LDFT_REQUIRE(n>=h && h>=occ && occ>0 && m.npoints>0 && max_iter>1 && dtol>0 && etol>0,"invalid molecular SCF dimensions or thresholds");
  ArenaScope scope(dev.arena()); auto& ar=dev.arena();
  const i64 nn=i64(n)*n,hh=i64(h)*h;
  double *s=ar.alloc<double>(nn),*core=ar.alloc<double>(nn),*v=ar.alloc<double>(nn),
         *f=ar.alloc<double>(nn),*j=ar.alloc<double>(nn),*k=ar.alloc<double>(nn),
         *trial=ar.alloc<double>(nn),*cs=ar.alloc<double>(i64(n)*h),
         *ss=ar.alloc<double>(hh),*ss_work=ar.alloc<double>(hh),*fs=ar.alloc<double>(hh),
         *eps=ar.alloc<double>(h),*exc=ar.alloc<double>(1);
  int* info=ar.alloc<int>(1);
  const int tile=std::min(m.npoints,128);
  double* grid_work=ar.alloc<double>(i64(12)*n*tile);
  std::vector<Quartet> qs; qs.reserve(4096);
  Quartet* queue=ar.alloc<Quartet>(qs.capacity());
  LDFT_CUDA(one_electron(dev.stream(),m.basis,n,m.primitives,m.atoms,m.natoms,s,core,v));
  parallel_for(dev,nn,[=] __device__(i64 i){ core[i]+=v[i]; });
  auto project=[&](const double* a,double* out){
    gemm(dev,false,false,n,h,n,1,a,n,m.cart_to_sph,n,cs,n);
    gemm(dev,true,false,h,h,n,1,m.cart_to_sph,n,cs,n,out,h);
  };
  project(s,ss);
  int lwork=0;
  LDFT_LIB("sygvd query", cusolverDnDsygvd_bufferSize(dev.solver(),CUSOLVER_EIG_TYPE_1,CUSOLVER_EIG_MODE_VECTOR,
                CUBLAS_FILL_MODE_LOWER,h,fs,h,ss_work,h,eps,&lwork));
  double* work=ar.alloc<double>(lwork);
  auto diagonalize=[&](const double* matrix,double* next){
    project(matrix,fs);
    dev.copy(ss_work,ss,hh*sizeof(double));
    LDFT_LIB("sygvd",cusolverDnDsygvd(dev.solver(),CUSOLVER_EIG_TYPE_1,CUSOLVER_EIG_MODE_VECTOR,
                CUBLAS_FILL_MODE_LOWER,h,fs,h,ss_work,h,eps,work,lwork,info));
    int status;dev.download(&status,info,sizeof(int));
    LDFT_REQUIRE(status==0,"generalized molecular eigensolve failed: "<<status);
    gemm(dev,false,false,n,occ,h,1,m.cart_to_sph,n,fs,h,cs,n);
    gemm(dev,false,true,n,n,occ,2,cs,n,cs,n,next,n);
  };
  diagonalize(core,d);
  double prev=0;
  MolecularScfResult result{};
  for(int it=1;it<=max_iter;++it){
    jk_build(dev,m,d,queue,qs,j,k);
    dev.zero(v,nn*sizeof(double)); dev.zero(exc,sizeof(double));
    for(int offset=0;offset<m.npoints;offset+=tile){
      int count=std::min(tile,m.npoints-offset);
      LDFT_CUDA(xc_tile(dev.blas(),m.basis,n,m.primitives,m.points_xyzw+4LL*offset,count,d,grid_work,exc,v));
    }
    parallel_for(dev,nn,[=] __device__(i64 i){ f[i]=core[i]+j[i]-.5*k[i]+v[i]; });
    auto trace=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){ acc[0]+=d[i]*(core[i]+.5*j[i]-.25*k[i]); });
    double xc; dev.download(&xc,exc,sizeof(double));
    double e=trace[0]+xc+m.nuclear_repulsion;
    diagonalize(f,trial);
    auto err=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){ double x=trial[i]-d[i];acc[0]+=x*x; });
    double rms=std::sqrt(err[0]/nn);
    bool ok=it>1 && rms<dtol && std::abs(e-prev)<etol;
    result={ok,it,e,rms};
    if(ok || it==max_iter) {
      dev.copy(d,trial,nn*sizeof(double));
      parallel_for(dev,i64(n)*occ,[=] __device__(i64 i){trial[i]=cs[i]*eps[i/n];});
      gemm(dev,false,true,n,n,occ,2,trial,n,cs,n,weighted,n);
      break;
    }
    parallel_for(dev,nn,[=] __device__(i64 i){d[i]=.5*(trial[i]+d[i]);});
    prev=e;
  }
  return result;
}
}
