#include "solvers/molecular_scf.hpp"
#include "solvers/molecular_fit.hpp"
#include "crystal/molecular_setup.hpp"
#include "operators/molecular_grid.hpp"
#include "operators/screened_molecular_grid.hpp"
#include "operators/molecular_d3.hpp"
#include "core/parallel_for.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
namespace ldft::molecular {
namespace {
template<class T> T* send(Device& dev,const std::vector<T>& a){
  auto* p=dev.arena().alloc<T>(a.size());dev.upload(p,a.data(),a.size()*sizeof(T));return p;
}
MoleculeView upload(Device& dev,const GaussianMolecule& h) {
  return {send(dev,h.orbitals),send(dev,h.primitives),send(dev,h.nuclei),send(dev,h.transform),send(dev,h.points_xyzw),
          int(h.orbitals.size()),h.nsph,int(h.nuclei.size()),int(h.points_xyzw.size()/4),h.nocc,h.nuclear_repulsion};
}
// Coordinate-dependent terms in the stationary SCF Lagrangian, keeping D and W fixed.
// The moving quadrature and its weights are rebuilt at every displaced geometry.
double local_lagrangian(Device& dev,const std::vector<Nucleus>& a,int charge,int nr,const double* d,const double* w){
  ArenaScope sc(dev.arena());auto h=prepare_def2(a,charge,nr);auto m=upload(dev,h);
  auto& ar=dev.arena();i64 nn=i64(m.ncart)*m.ncart;
  auto *s=ar.alloc<double>(nn),*t=ar.alloc<double>(nn),*v=ar.alloc<double>(nn);
  LDFT_CUDA(one_electron(dev.stream(),m.basis,m.ncart,m.primitives,m.atoms,m.natoms,s,t,v));
  auto sum=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){acc[0]+=d[i]*(t[i]+v[i])-w[i]*s[i];});
  double* xc=ar.alloc_zero<double>(1);dev.zero(v,nn*sizeof(double));
  double* scratch=ar.alloc<double>(i64(12)*m.ncart*128);
  for(int off=0;off<m.npoints;off+=128){
    LDFT_CUDA(xc_tile(dev.blas(),m.basis,m.ncart,m.primitives,m.points_xyzw+4LL*off,
                      std::min(128,m.npoints-off),d,scratch,xc,v));
  }
  double e;dev.download(&e,xc,sizeof(double));
  return sum[0]+e+m.nuclear_repulsion;
}
void fitted_local_gradient(Device& dev,const GaussianMolecule& h,const MoleculeView& m,
                           const double* d,const double* w,const double* c,double* grad){
  ArenaScope scope(dev.arena());int no=m.nocc,n=m.ncart,na=m.natoms;
  auto* owners=send(dev,h.ao_to_atom);auto* grid_owner=send(dev,h.grid_owner);
  LDFT_CUDA(one_electron_gradient(dev.stream(),m.basis,n,m.primitives,m.atoms,na,owners,d,w,grad));
  auto* scratch=m.tiles?nullptr:dev.arena().alloc<double>(128LL*(12*n+6));
  auto* energy=dev.arena().alloc_zero<double>(1);
  if(m.tiles)screened_xc_grid(dev,*m.tiles,m.tile_indices,m.basis,n,m.primitives,m.points_xyzw,
                              c,no,energy,nullptr,m.atoms,na,owners,grid_owner,grad);
  else for(int off=0;off<m.npoints;off+=128){
    LDFT_CUDA(xc_force_tile(dev.blas(),m.basis,n,m.primitives,m.atoms,na,owners,grid_owner+off,
              m.points_xyzw+4LL*off,std::min(128,m.npoints-off),c,no,scratch,energy,grad));
  }
  std::vector<double> nuclear(3*na,0.);
  for(int i=0;i<na;++i)for(int j=0;j<i;++j){
    auto& a=h.nuclei[i];auto& b=h.nuclei[j];
    double delta[3],rr=0;
    for(int k=0;k<3;++k){delta[k]=a.center[k]-b.center[k];rr+=delta[k]*delta[k];}
    for(int k=0;k<3;++k){
      double x=-a.charge*b.charge*delta[k]/(rr*std::sqrt(rr));
      nuclear[3*i+k]+=x;nuclear[3*j+k]-=x;
    }
  }
  auto* ng=send(dev,nuclear);parallel_for(dev,3*na,[=] __device__(i64 i){grad[i]+=ng[i];});
}
void ee_gradient(Device& dev,const MoleculeView& m,const std::vector<int>& owners,const double* d,const QuartetList& quartets,double* grad){
  ArenaScope scope(dev.arena());auto* at=send(dev,owners);
  quartets.batches(dev,[&](const Quartet* q,int count){
    LDFT_CUDA(direct_jk_gradient(dev.stream(),m.basis,m.primitives,q,count,at,d,m.ncart,.3,.15,1.,grad));
  });
}
}
}
// Positions in Bohr; energy and forces are returned in atomic units. No Python dependencies.
static int label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                                    double integral_tol,double* energy,double* forces,int* iterations,char* errmsg,size_t errlen,bool fitted,double grid_tol=0,
                                    const double* seed=nullptr,int seed_occ=0,int seed_sph=0){
  using namespace ldft;using namespace ldft::molecular;
  try {
    LDFT_REQUIRE(nat>0 && z && xyz && energy && iterations,"invalid molecular label arguments");
    std::vector<Nucleus> atoms(nat);
    for(int i=0;i<nat;++i){std::copy_n(xyz+3*i,3,atoms[i].center);atoms[i].charge=z[i];}
    if(fitted && std::getenv("LOUPDFT_FIT_TIMING"))std::fprintf(stderr,"Preparing %d-atom basis and grid\n",nat);
    const char* grid_impl=std::getenv("LOUPDFT_MOLECULAR_GRID_SETUP");
    LDFT_REQUIRE(!grid_impl || std::strcmp(grid_impl,"cuda")==0 || std::strcmp(grid_impl,"host")==0,
                 "grid setup must be host or cuda");
    const bool device_grid=grid_impl ? std::strcmp(grid_impl,"cuda")==0 : nat>=32;
    auto host=prepare_def2(atoms,charge,radial_order,device_grid);
    if(fitted && std::getenv("LOUPDFT_FIT_TIMING"))std::fprintf(stderr,"Grid %zu points; basis %zu Cartesian\n",host.points_xyzw.size()/4,host.orbitals.size());
    size_t n=host.orbitals.size(),h=host.nsph;
    if(seed || seed_occ || seed_sph)
      LDFT_REQUIRE(seed && seed_occ==host.nocc && seed_sph==host.nsph,"occupied seed dimensions differ from molecular basis");
    std::vector<double> coarse_guess;
    const char* guess=std::getenv("LOUPDFT_MOLECULAR_INITIAL_BASIS");
    const bool extra_radial=guess && std::strcmp(guess,"nested-radial-pbe")==0;
    if(fitted && !seed && guess && (extra_radial || std::strcmp(guess,"nested-pbe")==0)){
      coarse_guess=nested_pbe_guess(host,extra_radial);
      if(!coarse_guess.empty())seed=coarse_guess.data();
    }
    // Dense matrices, eigensolver workspace, quadrature, plus the simultaneously live displaced grid.
    size_t bytes=(48ULL<<20)+8*(16*n*n+9*h*h+6*n*h+12*n*128+3*host.points_xyzw.size());
    if(fitted)bytes+=8*(2*n*n+2*n*host.nocc+4*n+128*host.nocc*host.nocc)+(64ULL<<20);
    const char* xc_matrix=std::getenv("LOUPDFT_MOLECULAR_XC_MATRIX");
    const char* k_schedule=std::getenv("LOUPDFT_MOLECULAR_K_SCHEDULE");
    if(fitted && k_schedule && std::strcmp(k_schedule,"alternate")==0)
      bytes+=sizeof(double)*n*n+256;
    if(fitted && k_schedule && std::strcmp(k_schedule,"compressed")==0)
      bytes+=sizeof(double)*(n*host.nocc+4ULL*host.nocc*host.nocc)+1024;
    if(grid_tol>0 && xc_matrix && (std::strcmp(xc_matrix,"anchored")==0 || std::strcmp(xc_matrix,"projected")==0))
      bytes+=sizeof(double)*(n*n+5*(host.points_xyzw.size()/4))+512;
    GridTiles tiles;
    LDFT_REQUIRE(std::isfinite(grid_tol) && grid_tol>=0,"invalid grid tolerance");
    if(grid_tol>0){
      tiles=prepare_grid_tiles(host,grid_tol);
      size_t cap=tiles.largest;
      const char* force_precision=std::getenv("LOUPDFT_MOLECULAR_XC_FORCE_ORBITALS");
      if(fitted && forces && force_precision && std::strcmp(force_precision,"fp32")==0)
        bytes+=sizeof(float)*(cap*host.nocc+512*(2*cap+host.nocc))+256;
      const char* pair_cache=std::getenv("LOUPDFT_MOLECULAR_PARTITION_CACHE");
      if(fitted && forces && pair_cache && (std::strcmp(pair_cache,"1")==0 || (nat<=1024 && (std::strcmp(pair_cache,"compact")==0 || std::strcmp(pair_cache,"bounded")==0))))
        bytes+=sizeof(double2)*size_t(nat)*nat+256;
      bytes+=tiles.basis.size()*sizeof(int)+8*(cap*cap+cap*host.nocc+128*(12*cap+4*host.nocc+6))+cap*(sizeof(Gaussian)+sizeof(int));
      if(std::getenv("LOUPDFT_FIT_TIMING"))std::fprintf(stderr,"Grid screening %.1e tiles %zu mean active %.1f/%zu max %zu\n",grid_tol,tiles.tiles.size(),double(tiles.basis.size())/tiles.tiles.size(),n,cap);
    }
    Device dev(bytes);
    if(fitted)configure_molecular_blas(dev);
    auto m=upload(dev,host);auto& ar=dev.arena();
    if(grid_tol>0){m.tiles=&tiles;if(!tiles.basis.empty())m.tile_indices=send(dev,tiles.basis);}
    auto *d=ar.alloc<double>(n*n),*w=ar.alloc<double>(n*n),*grad=ar.alloc<double>(3*nat);
    std::unique_ptr<QuartetList> quartets;
    std::unique_ptr<MolecularFit> fit;
    double* occupied=nullptr;
    MolecularScfResult result;
    if(fitted){
      occupied=ar.alloc<double>(n*host.nocc);
      fit=std::make_unique<MolecularFit>(dev,host,integral_tol,forces!=nullptr);
      result=molecular_df_scf(dev,m,d,w,*fit,occupied,seed);
    }else{
      quartets=std::make_unique<QuartetList>(dev,m.basis,m.primitives,m.ncart,integral_tol);
      result=molecular_scf(dev,m,d,w,*quartets);
    }
    *iterations=result.iterations;
    LDFT_REQUIRE(result.converged,"molecular SCF did not converge, density rms "<<result.density_rms);
    double e=result.energy+molecular_d3(dev,m.atoms,nat,grad);
    if(forces){
      if(fitted){fit->gradient(host,d,occupied,grad);fitted_local_gradient(dev,host,m,d,w,occupied,grad);}
      else ee_gradient(dev,m,host.ao_to_atom,d,*quartets,grad);
      std::vector<double> g(3*nat);dev.download(g.data(),grad,g.size()*sizeof(double));
      constexpr double step=1e-4;
      if(!fitted)for(int i=0;i<nat;++i)for(int k=0;k<3;++k){
        double x=atoms[i].center[k];
        atoms[i].center[k]=x+step;double ep=local_lagrangian(dev,atoms,charge,radial_order,d,w);
        atoms[i].center[k]=x-step;double em=local_lagrangian(dev,atoms,charge,radial_order,d,w);
        atoms[i].center[k]=x;g[3*i+k]+=(ep-em)/(2*step);
      }
      for(size_t i=0;i<g.size();++i)forces[i]=-g[i];
    }
    *energy=e;return 0;
  } catch(const std::exception& ex) { if(errmsg && errlen)std::snprintf(errmsg,errlen,"%s",ex.what());return 1; }
}
extern "C" int ldft_molecular_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                                    double integral_tol,double* energy,double* forces,int* iterations,char* errmsg,size_t errlen){
  return label(nat,z,xyz,charge,radial_order,integral_tol,energy,forces,iterations,errmsg,errlen,false);
}
extern "C" int ldft_molecular_df_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                                    double integral_tol,double* energy,double* forces,int* iterations,char* errmsg,size_t errlen){
  return label(nat,z,xyz,charge,radial_order,integral_tol,energy,forces,iterations,errmsg,errlen,true);
}
extern "C" int ldft_molecular_screened_df_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                                    double integral_tol,double grid_tol,double* energy,double* forces,int* iterations,char* errmsg,size_t errlen){
  return label(nat,z,xyz,charge,radial_order,integral_tol,energy,forces,iterations,errmsg,errlen,true,grid_tol);
}

extern "C" int ldft_molecular_seeded_df_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                                  double integral_tol,double grid_tol,const double* seed,int nocc,int nsph,
                                  double* energy,double* forces,int* iterations,char* errmsg,size_t errlen){
  return label(nat,z,xyz,charge,radial_order,integral_tol,energy,forces,iterations,errmsg,errlen,true,
               grid_tol,seed,nocc,nsph);
}
