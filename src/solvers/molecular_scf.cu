#include "molecular_scf.hpp"
#include "molecular_fit.hpp"
#include "molecular_fock_mixer.hpp"
#include "crystal/molecular_seed_tables.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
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
// Diagonalize the modified extended-Huckel Hamiltonian in the minimal space of
// occupied neutral-atom orbitals and lift the result to the full Cartesian basis.
bool huckel_guess(Device& dev,const MoleculeView& m,const double* overlap,double* occupied,double* density,const std::vector<int>* parent=nullptr){
  std::vector<Nucleus> atoms(m.natoms);
  dev.download(atoms.data(),m.atoms,atoms.size()*sizeof(Nucleus));
  int h=m.nsph,n=m.ncart,q=0,rows=0;
  for(const auto& a:atoms){
    const auto ref=data::seed_atom(int(a.charge));
    rows+=ref.rows;q+=ref.cols;
  }
  LDFT_REQUIRE((parent && int(parent->size())==h) || (!parent && rows==h),"atomic seed is incompatible with the molecular basis");
  if(q<m.nocc)return false;
  std::vector<double> coefficients(i64(rows)*q,0.),energies;
  int row=0,col=0;
  for(const auto& a:atoms){
    const auto ref=data::seed_atom(int(a.charge));
    for(int j=0;j<ref.cols;++j)
      std::copy_n(ref.coeff+j*ref.rows,ref.rows,coefficients.data()+i64(col+j)*rows+row);
    energies.insert(energies.end(),ref.energy,ref.energy+ref.cols);
    row+=ref.rows;col+=ref.cols;
  }
  if(parent){
    std::vector<double> subset(i64(h)*q);
    for(int i=0;i<h;++i){
      const int source=parent->at(i);
      LDFT_REQUIRE(source>=0 && source<rows,"invalid parent orbital index");
      for(int j=0;j<q;++j)subset[i+i64(j)*h]=coefficients[source+i64(j)*rows];
    }
    coefficients.swap(subset);
  }
  ArenaScope scope(dev.arena());auto& ar=dev.arena();
  auto* b=ar.alloc<double>(i64(h)*q);dev.upload(b,coefficients.data(),coefficients.size()*sizeof(double));
  auto* tmp=ar.alloc<double>(i64(h)*q);
  auto* metric=ar.alloc<double>(i64(q)*q);auto* ham=ar.alloc<double>(i64(q)*q);
  auto* eigen=ar.alloc<double>(q);dev.upload(eigen,energies.data(),q*sizeof(double));
  gemm(dev,false,false,h,q,h,1.,overlap,h,b,h,tmp,h);
  gemm(dev,true,false,q,q,h,1.,b,h,tmp,h,metric,q);
  parallel_for(dev,i64(q)*q,[=] __device__(i64 ix){
    int i=ix%q,j=ix/q;
    double sum=eigen[i]+eigen[j],delta=(eigen[i]-eigen[j])/sum;
    double u=delta*delta;
    ham[ix]=i==j?eigen[i]:.5*(1.75+u-.75*u*u)*sum*metric[ix];
  });
  int work_size;
  LDFT_LIB("Huckel workspace",cusolverDnDsygvd_bufferSize(dev.solver(),CUSOLVER_EIG_TYPE_1,
           CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,q,ham,q,metric,q,eigen,&work_size));
  auto* work=ar.alloc<double>(work_size);auto* info=ar.alloc<int>(1);
  LDFT_LIB("Huckel solve",cusolverDnDsygvd(dev.solver(),CUSOLVER_EIG_TYPE_1,CUSOLVER_EIG_MODE_VECTOR,
           CUBLAS_FILL_MODE_LOWER,q,ham,q,metric,q,eigen,work,work_size,info));
  int status;dev.download(&status,info,sizeof(status));
  if(status!=0)return false;
  gemm(dev,false,false,h,m.nocc,q,1.,b,h,ham,q,tmp,h);
  gemm(dev,false,false,n,m.nocc,h,1.,m.cart_to_sph,n,tmp,h,occupied,n);
  gemm(dev,false,true,n,n,m.nocc,2.,occupied,n,occupied,n,density,n);
  return true;
}
}
static MolecularScfResult solve(Device& dev,const MoleculeView& m,double* d,double* weighted,
                                 const QuartetList* quartets,MolecularFit* fit,double* occupied,
                                 int max_iter,double dtol,double etol,const double* initial=nullptr,const std::vector<int>* parent=nullptr){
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
  auto option=[&](const char* key)->const char*{return parent?nullptr:std::getenv(key);};
  const char* mixer_mode=parent?"anderson":option("LOUPDFT_MOLECULAR_MIXER");
  const bool cdiis=fit && mixer_mode && std::strcmp(mixer_mode,"cdiis")==0;
  if(fit && mixer_mode)LDFT_REQUIRE(cdiis || std::strcmp(mixer_mode,"anderson")==0 || std::strcmp(mixer_mode,"damped")==0,
                                    "unknown molecular Fock mixer");
  const bool anderson=cdiis || (fit && mixer_mode && std::strcmp(mixer_mode,"anderson")==0);
  double* chol=nullptr;
  if(cdiis){
    chol=ar.alloc<double>(hh);dev.copy(chol,ss,hh*sizeof(double));
    int size;
    LDFT_LIB("CDIIS overlap workspace",cusolverDnDpotrf_bufferSize(dev.solver(),CUBLAS_FILL_MODE_LOWER,h,chol,h,&size));
    ArenaScope temporary(ar);
    LDFT_LIB("CDIIS overlap",cusolverDnDpotrf(dev.solver(),CUBLAS_FILL_MODE_LOWER,h,chol,h,ar.alloc<double>(size),size,info));
    int status;dev.download(&status,info,sizeof(status));
    LDFT_REQUIRE(status==0,"CDIIS overlap factorization failed: "<<status);
  }
  MolecularFockMixer mixer;
  if(anderson)dev.copy(previous_f,core,nn*sizeof(double));
  const char* seed=parent?"huckel":option("LOUPDFT_MOLECULAR_SEED");
  LDFT_REQUIRE(!seed || std::strcmp(seed,"huckel")==0 || std::strcmp(seed,"core")==0,
               "molecular seed must be core or huckel");
  if(initial){
    // The spherical overlap and Cartesian transform are the same ones used by the eigensolver.
    dev.upload(fs,initial,i64(h)*occ*sizeof(double));
    gemm(dev,false,false,h,occ,h,1.,ss,h,fs,h,ss_work,h);
    gemm(dev,true,false,occ,occ,h,1.,fs,h,ss_work,h,j,occ);
    std::vector<double> metric(i64(occ)*occ);dev.download(metric.data(),j,metric.size()*sizeof(double));
    for(int col=0;col<occ;++col)for(int row=0;row<occ;++row)
      LDFT_REQUIRE(std::abs(metric[row+i64(col)*occ]-(row==col))<1e-7,"occupied seed failed overlap check");
    gemm(dev,false,false,n,occ,h,1.,m.cart_to_sph,n,fs,h,cs,n);
    gemm(dev,false,true,n,n,occ,2.,cs,n,cs,n,d,n);
  }else if(!fit || !seed || std::strcmp(seed,"huckel")!=0 || !huckel_guess(dev,m,ss,cs,d,parent))
    diagonalize(core,d);
  double prev=0;
  MolecularScfResult result{};
  const bool time_iterations=fit && std::getenv("LOUPDFT_FIT_TIMING");
  const char* xc_mode=option("LOUPDFT_MOLECULAR_XC_MATRIX");
  const bool projected=m.tiles && xc_mode && std::strcmp(xc_mode,"projected")==0;
  const bool anchored=projected || (m.tiles && xc_mode && std::strcmp(xc_mode,"anchored")==0);
  const bool mixed_xc=m.tiles && xc_mode && (anchored || std::strcmp(xc_mode,"mixed")==0);
  double* base_potential=anchored?ar.alloc<double>(nn):nullptr;
  double* base_weights=anchored?ar.alloc<double>(5LL*m.npoints):nullptr;
  bool have_base=false,confirm=false,polished_base=false;
  const char* ri_mode=option("LOUPDFT_MOLECULAR_RI_MATRIX");
  const bool tensor_ri=fit && ri_mode &&
                       (std::strcmp(ri_mode,"tf32")==0 || std::strcmp(ri_mode,"bf16x9")==0);
  const bool mixed_ri=tensor_ri || (fit && ri_mode && std::strcmp(ri_mode,"mixed")==0);
  LDFT_REQUIRE(!ri_mode || !fit || mixed_ri || std::strcmp(ri_mode,"fp64")==0,
               "RI exchange matrix precision must be mixed, tf32, bf16x9 or fp64");
  const char* residual_mode=option("LOUPDFT_MOLECULAR_RESIDUAL");
  const bool projector=fit && residual_mode && std::strcmp(residual_mode,"projector")==0;
  LDFT_REQUIRE(!fit || !residual_mode || projector || std::strcmp(residual_mode,"ao")==0,
               "molecular convergence residual must be projector or ao");
  double final_tol=projector?1e-8:dtol;
  if(const char* value=fit?option("LOUPDFT_MOLECULAR_SCF_RESIDUAL_TOL"):nullptr){
    char* end=nullptr;
    final_tol=std::strtod(value,&end);
    LDFT_REQUIRE(end!=value && *end=='\0' && std::isfinite(final_tol) && final_tol>0.,
                 "invalid molecular SCF residual tolerance");
  }
  auto density_error=[&](){
    if(!projector){
      auto err=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){double x=trial[i]-d[i];acc[0]+=x*x;});
      return std::sqrt(err[0]/nn);
    }
    // k holds the old occupied C. Project the new C into its orthogonal
    // complement explicitly to avoid subtracting nearly equal traces.
    gemm(dev,false,false,n,occ,n,1.,s,n,cs,n,v,n);
    gemm(dev,true,false,occ,occ,n,1.,k,n,v,n,fs,occ);
    gemm(dev,false,false,n,occ,occ,1.,k,n,fs,occ,j,n);
    const i64 nc=i64(n)*occ;
    parallel_for(dev,nc,[=] __device__(i64 i){j[i]=cs[i]-j[i];});
    gemm(dev,false,false,n,occ,n,1.,s,n,j,n,v,n);
    auto err=reduce_sum<1>(dev,nc,[=] __device__(i64 i,double* acc){acc[0]+=j[i]*v[i];});
    LDFT_REQUIRE(std::isfinite(err[0]) && err[0]>=0.,"invalid occupied-projector residual");
    return std::sqrt(err[0]/occ);
  };
  const char* schedule=option("LOUPDFT_MOLECULAR_FOURIER_SCHEDULE");
  const bool staged=fit && fit->uses_fourier() && schedule && std::strcmp(schedule,"staged")==0;
  LDFT_REQUIRE(!schedule || staged || std::strcmp(schedule,"fixed")==0,
               "staged Fourier SCF requires Fourier long-range exchange");
  const char* polish_mode=option("LOUPDFT_MOLECULAR_POLISH_SCHEDULE");
  const bool late_polish=polish_mode && std::strcmp(polish_mode,"late")==0;
  LDFT_REQUIRE(!polish_mode || late_polish || std::strcmp(polish_mode,"standard")==0,
               "unknown molecular precision polish schedule");
  const double polish_threshold=late_polish?1e-6:1e-4;
  const int polish_iteration=late_polish?std::max(1,std::min(18,max_iter-4)):12;
  bool polish=false;
  const char* k_schedule=option("LOUPDFT_MOLECULAR_K_SCHEDULE");
  const bool compressed=fit && k_schedule && std::strcmp(k_schedule,"compressed")==0;
  const bool alternate=k_schedule && std::strcmp(k_schedule,"alternate")==0;
  LDFT_REQUIRE(!alternate || (fit && fit->has_separate_coulomb()),
               "alternating exchange requires a separate Coulomb fit");
  LDFT_REQUIRE(!k_schedule || alternate || compressed || std::strcmp(k_schedule,"full")==0,"unknown molecular exchange schedule");
  double* saved_k=alternate?ar.alloc<double>(nn):nullptr;
  bool full_exchange=!alternate,cached_polish=false;
  int early_bits=0,original_bit_cap=0;
  if(const char* value=option("LOUPDFT_MOLECULAR_RI_EARLY_BITS")){
    char* end=nullptr;long bits=std::strtol(value,&end,10);
    const char* mode=option("LOUPDFT_MOLECULAR_GEMM");
    LDFT_REQUIRE(fit && mode && std::strcmp(mode,"emulated")==0 && end!=value && *end=='\0'
                 && (bits==32 || bits==40 || bits==48),"early RI bits require emulated GEMM and 32, 40 or 48 bits");
    early_bits=static_cast<int>(bits);
    LDFT_LIB("original RI mantissa cap",cublasGetFixedPointEmulationMaxMantissaBitCount(dev.blas(),&original_bit_cap));
  }
  double initial_shift=0.;
  if(const char* value=option("LOUPDFT_MOLECULAR_INITIAL_SHIFT_HA")){
    char* end=nullptr;initial_shift=std::strtod(value,&end);
    LDFT_REQUIRE(fit && end!=value && *end=='\0' && std::isfinite(initial_shift) && initial_shift>=0.,
                 "invalid molecular initial level shift");
  }
  for(int it=1;it<=max_iter;++it){
    const auto start=std::chrono::steady_clock::now();
    const bool reuse=!full_exchange && it>=4 && it%2==0 && cached_polish==polish;
    if(parent){fit->build_coulomb(d,j);dev.zero(k,nn*sizeof(double));}
    else if(reuse){
      fit->build_coulomb(d,j);
      dev.copy(k,saved_k,nn*sizeof(double));
    }else if(fit){
      const bool fixed_bits=early_bits && !polish;
      if(fixed_bits)dev.set_gemm_emulation(3,early_bits);
      fit->build(d,cs,j,k,mixed_ri && !polish && !compressed,staged && !polish,tensor_ri,compressed && !polish);
      if(fixed_bits){
        LDFT_LIB("restore RI mantissa cap",cublasSetFixedPointEmulationMaxMantissaBitCount(dev.blas(),original_bit_cap));
        dev.set_gemm_emulation(3,0);
      }
      if(time_iterations && early_bits)
        std::fprintf(stderr,"RI exchange mantissa bits %d (0 = dynamic)\n",fixed_bits?early_bits:0);
      if(!full_exchange){dev.copy(saved_k,k,nn*sizeof(double));cached_polish=polish;}
    }
    else jk_build(dev,m,d,*quartets,j,k);
    auto jk_done=start,xc_done=start;
    if(time_iterations){dev.sync();jk_done=std::chrono::steady_clock::now();}
    const bool save_base=projected?(!have_base && (it>=4 || polish)) || (polish && !polished_base):
                                    anchored && polish && !have_base;
    const bool delta=anchored && have_base && !confirm && !save_base;
    const bool action_update=projected && delta;
    if(action_update)dev.zero(v,i64(n)*occ*sizeof(double));
    else if(delta)dev.copy(v,base_potential,nn*sizeof(double));
    else dev.zero(v,nn*sizeof(double));
    dev.zero(exc,sizeof(double));
    if(m.tiles)screened_xc_grid_anchor(dev,*m.tiles,m.tile_indices,m.basis,n,m.primitives,m.points_xyzw,
                                cs,occ,exc,v,nullptr,0,nullptr,nullptr,nullptr,polish || (projected && save_base),
                                save_base?base_weights:nullptr,delta?base_weights:nullptr,action_update);
    else for(int offset=0;offset<m.npoints;offset+=tile){
      int count=std::min(tile,m.npoints-offset);
      if(parent)LDFT_CUDA(pbe_seed_tile(dev.blas(),m.basis,n,m.primitives,m.points_xyzw+4LL*offset,count,d,grid_work,exc,v));
      else LDFT_CUDA(xc_tile(dev.blas(),m.basis,n,m.primitives,m.points_xyzw+4LL*offset,count,d,grid_work,exc,v,fit?cs:nullptr,occ));
    }
    if(action_update){
      // With A=(V-Vref)C and Q=SC, the symmetric correction
      // Y Q^T + Q Y^T, Y=A-Q(C^T A)/2, reproduces A since Q^T C=I.
      gemm(dev,false,false,n,occ,n,1.,s,n,cs,n,f,n);
      gemm(dev,true,false,occ,occ,n,1.,cs,n,v,n,fs,occ);
      gemm(dev,false,false,n,occ,occ,-.5,f,n,fs,occ,trial,n);
      parallel_for(dev,i64(n)*occ,[=] __device__(i64 i){v[i]+=trial[i];});
      gemm(dev,false,true,n,n,occ,1.,v,n,f,n,trial,n);
      parallel_for(dev,nn,[=] __device__(i64 i){
        v[i]=base_potential[i]+trial[i]+trial[i/n+(i%n)*n];
      });
    }
    if(save_base){dev.copy(base_potential,v,nn*sizeof(double));have_base=true;polished_base=polish;}
    if(time_iterations && projected)
      std::fprintf(stderr,"XC projected schedule %s\n",save_base?"anchor":action_update?"occupied action":confirm?"full verification":"full");
    if(time_iterations){dev.sync();xc_done=std::chrono::steady_clock::now();}
    parallel_for(dev,nn,[=] __device__(i64 i){ f[i]=core[i]+j[i]-.5*k[i]+v[i]; });
    auto trace=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){ acc[0]+=d[i]*(core[i]+.5*j[i]-.25*k[i]); });
    double xc; dev.download(&xc,exc,sizeof(double));
    double e=trace[0]+xc+m.nuclear_repulsion;
    if(fit){
      if(cdiis){
        // In the orthonormal spherical basis the occupied-projector
        // commutator is Q W^T - W Q^T, Q=L^-1 T^T F C, W=L^-1 T^T S C.
        const double one=1.;
        auto field=[&](const double* matrix,double* out){
          gemm(dev,false,false,n,occ,n,1.,matrix,n,cs,n,v,n);
          gemm(dev,true,false,h,occ,n,1.,m.cart_to_sph,n,v,n,out,h);
          LDFT_LIB("CDIIS normalize",cublasDtrsm(dev.blas(),CUBLAS_SIDE_LEFT,CUBLAS_FILL_MODE_LOWER,
                   CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,h,occ,&one,chol,h,out,h));
        };
        field(f,j);field(s,k);
        gemm(dev,false,true,h,h,occ,1.,j,h,k,h,fs,h);
        parallel_for(dev,hh,[=] __device__(i64 i){ss_work[i]=fs[i]-fs[i/h+(i%h)*h];});
        mixer.mix(dev,f,previous_f,nn,ss_work,hh);
      }else if(anderson)mixer.mix(dev,f,previous_f,nn);
      else if(it>1)parallel_for(dev,nn,[=] __device__(i64 i){f[i]=.5*(f[i]+previous_f[i]);});
      dev.copy(previous_f,f,nn*sizeof(double));
    }
    // Lower the occupied subspace in the overlap metric during the initial guess relaxation.
    // previous_f and the mixer history retain the unshifted potential.
    const double shift=it<=std::min(8,max_iter-2)?std::ldexp(initial_shift,-std::max(0,it-3)):0.;
    if(shift>0.){
      gemm(dev,false,false,n,occ,n,1.,s,n,cs,n,v,n);
      const double alpha=-shift,one=1.;
      LDFT_LIB("initial occupied shift",cublasDgemm(dev.blas(),CUBLAS_OP_N,CUBLAS_OP_T,
               n,n,occ,&alpha,v,n,v,n,&one,f,n));
    }
    if(projector)dev.copy(k,cs,i64(n)*occ*sizeof(double));
    diagonalize(f,trial);
    double rms=density_error();
    if(time_iterations){
      const auto end=std::chrono::steady_clock::now();
      std::fprintf(stderr,"SCF %d wall %.3f s energy %.12f Ha %s RMS %.4g JK %.3f XC %.3f other %.3f s\n",
                   it,std::chrono::duration<double>(end-start).count(),e,projector?"projector":"density",rms,
                   std::chrono::duration<double>(jk_done-start).count(),
                   std::chrono::duration<double>(xc_done-jk_done).count(),
                   std::chrono::duration<double>(end-xc_done).count());
    }
    bool ok=shift==0. && it>1 && rms<final_tol && std::abs(e-prev)<etol;
    if(!full_exchange){
      ok=false;
      if(rms<1e-5 || it>=std::max(1,std::min(16,max_iter-3))){
        full_exchange=true;
        if(anderson)mixer.reset();
      }
    }
    if((mixed_xc || mixed_ri || staged || compressed || early_bits) && !polish){
      ok=false;
      if(rms<polish_threshold || it>=polish_iteration){
        polish=true;
        if(anderson)mixer.reset();
      }
    }
    if(anchored && have_base && (!projected || polished_base) && !confirm && (rms<std::max(1e-7,final_tol) || it>=max_iter-3)){
      confirm=true;
      ok=false;
      if(anderson)mixer.reset();
    }
    if(anderson && ok){
      mixer.restore_raw(dev,f);
      diagonalize(f,trial);
      rms=density_error();ok=rms<final_tol;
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
    prev=reuse?std::numeric_limits<double>::infinity():e;
  }
  return result;
}
MolecularScfResult molecular_seed_pbe_scf(Device& dev,const MoleculeView& m,double* d,double* w,MolecularFit& fit,
                                          double* occupied,const std::vector<int>& parent){
  LDFT_REQUIRE(!m.tiles && fit.has_separate_coulomb(),"coarse PBE seed requires J factors and a plain grid");
  return solve(dev,m,d,w,nullptr,&fit,occupied,60,1e-5,1e-6,nullptr,&parent);
}
MolecularScfResult molecular_scf(Device& dev,const MoleculeView& m,double* d,double* w,const QuartetList& q,int it,double dt,double et){
  return solve(dev,m,d,w,&q,nullptr,nullptr,it,dt,et);
}
MolecularScfResult molecular_df_scf(Device& dev,const MoleculeView& m,double* d,double* w,MolecularFit& fit,double* c,const double* initial){
  return solve(dev,m,d,w,nullptr,&fit,c,120,1e-9,1e-10,initial);
}
}
