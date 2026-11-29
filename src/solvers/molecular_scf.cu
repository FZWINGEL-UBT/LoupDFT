#include "molecular_scf.hpp"
#include "molecular_fit.hpp"
#include "molecular_fock_mixer.hpp"
#include <cstring>
#include "operators/molecular_grid.hpp"
#include "operators/screened_molecular_grid.hpp"
#include "core/parallel_for.cuh"
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace ldft::molecular {
namespace {
void gemm(Device& dev,bool ta,bool tb,int m,int n,int k,double scale,const double* a,int lda,
          const double* b,int ldb,double* c,int ldc) {
  const double zero=0;
  LDFT_LIB("cublasDgemm",cublasDgemm(dev.blas(),ta?CUBLAS_OP_T:CUBLAS_OP_N,tb?CUBLAS_OP_T:CUBLAS_OP_N,
                                      m,n,k,&scale,a,lda,b,ldb,&zero,c,ldc));
}
void jk_build(Device& dev,const MoleculeView& m,const double* d,const QuartetList& quartets,
              double* j,double* k) {
  dev.zero(j,sizeof(double)*m.ncart*m.ncart);
  dev.zero(k,sizeof(double)*m.ncart*m.ncart);
  quartets.batches(dev,[&](const Quartet* q,int count){
    LDFT_CUDA(direct_jk(dev.stream(),m.basis,m.primitives,q,count,d,m.ncart,.3,.15,1.,j,k));
  });
}
}
static MolecularScfResult solve(Device& dev,const MoleculeView& m,double* d,double* weighted,
                                 const QuartetList* quartets,MolecularFit* fit,double* occupied,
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
  auto* previous_f=fit?ar.alloc<double>(nn):nullptr;
  const char* mixer_mode=std::getenv("LOUPDFT_MOLECULAR_MIXER");
  if(fit && mixer_mode)LDFT_REQUIRE(std::strcmp(mixer_mode,"anderson")==0 || std::strcmp(mixer_mode,"damped")==0,
                                    "unknown molecular Fock mixer");
  const bool anderson=fit && mixer_mode && std::strcmp(mixer_mode,"anderson")==0;
  MolecularFockMixer mixer;
  if(anderson)dev.copy(previous_f,core,nn*sizeof(double));
  diagonalize(core,d);
  double prev=0;
  MolecularScfResult result{};
  const bool time_iterations=fit && std::getenv("LOUPDFT_FIT_TIMING");
  for(int it=1;it<=max_iter;++it){
    const auto start=std::chrono::steady_clock::now();
    if(fit)fit->build(d,cs,j,k);
    else jk_build(dev,m,d,*quartets,j,k);
    dev.zero(v,nn*sizeof(double)); dev.zero(exc,sizeof(double));
    if(m.tiles)screened_xc_grid(dev,*m.tiles,m.tile_indices,m.basis,n,m.primitives,m.points_xyzw,
                                cs,occ,exc,v);
    else for(int offset=0;offset<m.npoints;offset+=tile){
      int count=std::min(tile,m.npoints-offset);
      LDFT_CUDA(xc_tile(dev.blas(),m.basis,n,m.primitives,m.points_xyzw+4LL*offset,count,d,grid_work,exc,v,fit?cs:nullptr,occ));
    }
    parallel_for(dev,nn,[=] __device__(i64 i){ f[i]=core[i]+j[i]-.5*k[i]+v[i]; });
    auto trace=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){ acc[0]+=d[i]*(core[i]+.5*j[i]-.25*k[i]); });
    double xc; dev.download(&xc,exc,sizeof(double));
    double e=trace[0]+xc+m.nuclear_repulsion;
    if(fit){
      if(anderson)mixer.mix(dev,f,previous_f,nn);
      else if(it>1)parallel_for(dev,nn,[=] __device__(i64 i){f[i]=.5*(f[i]+previous_f[i]);});
      dev.copy(previous_f,f,nn*sizeof(double));
    }
    diagonalize(f,trial);
    auto err=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){ double x=trial[i]-d[i];acc[0]+=x*x; });
    double rms=std::sqrt(err[0]/nn);
    if(time_iterations)std::fprintf(stderr,"SCF %d wall %.3f s energy %.12f Ha density RMS %.4g\n",it,
                          std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),e,rms);
    bool ok=it>1 && rms<dtol && std::abs(e-prev)<etol;
    if(anderson && ok){
      mixer.restore_raw(dev,f);
      diagonalize(f,trial);
      auto raw_err=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){double x=trial[i]-d[i];acc[0]+=x*x;});
      rms=std::sqrt(raw_err[0]/nn);ok=rms<dtol;
      if(!ok){mixer.reset();dev.copy(previous_f,f,nn*sizeof(double));}
    }
    result={ok,it,e,rms};
    if(ok || it==max_iter) {
      if(occupied)dev.copy(occupied,cs,i64(n)*occ*sizeof(double));
      dev.copy(d,trial,nn*sizeof(double));
      parallel_for(dev,i64(n)*occ,[=] __device__(i64 i){trial[i]=cs[i]*eps[i/n];});
      gemm(dev,false,true,n,n,occ,2,trial,n,cs,n,weighted,n);
      break;
    }
    if(fit)dev.copy(d,trial,nn*sizeof(double));
    else parallel_for(dev,nn,[=] __device__(i64 i){d[i]=.5*(trial[i]+d[i]);});
    prev=e;
  }
  return result;
}
MolecularScfResult molecular_scf(Device& dev,const MoleculeView& m,double* d,double* w,const QuartetList& q,int it,double dt,double et){
  return solve(dev,m,d,w,&q,nullptr,nullptr,it,dt,et);
}
MolecularScfResult molecular_df_scf(Device& dev,const MoleculeView& m,double* d,double* w,MolecularFit& fit,double* c){
  return solve(dev,m,d,w,nullptr,&fit,c,120,1e-9,1e-10);
}
}
