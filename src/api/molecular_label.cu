#include "solvers/molecular_scf.hpp"
#include "crystal/molecular_setup.hpp"
#include "operators/molecular_grid.hpp"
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
void ee_gradient(Device& dev,const MoleculeView& m,const std::vector<int>& owners,const double* d,double* grad){
  ArenaScope scope(dev.arena());auto* at=send(dev,owners);
  constexpr int cap=4096;auto* queue=dev.arena().alloc<Quartet>(cap);std::vector<Quartet> q;q.reserve(cap);
  auto flush=[&](){if(q.empty())return;dev.upload(queue,q.data(),q.size()*sizeof(Quartet));
    LDFT_CUDA(direct_jk_gradient(dev.stream(),m.basis,m.primitives,queue,q.size(),at,d,m.ncart,.3,.15,1.,grad));q.clear();};
  for(int a=0;a<m.ncart;++a)for(int b=0;b<=a;++b)for(int c=0;c<=a;++c)for(int e=0;e<=(a==c?b:c);++e){
    q.push_back({a,b,c,e});if(q.size()==cap)flush();
  }
  flush();
}
}
}
// Positions in Bohr; energy and forces are returned in atomic units. No Python dependencies.
extern "C" int ldft_molecular_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                                    double* energy,double* forces,int* iterations,char* errmsg,size_t errlen){
  using namespace ldft;using namespace ldft::molecular;
  try {
    LDFT_REQUIRE(nat>0 && z && xyz && energy && iterations,"invalid molecular label arguments");
    std::vector<Nucleus> atoms(nat);
    for(int i=0;i<nat;++i){std::copy_n(xyz+3*i,3,atoms[i].center);atoms[i].charge=z[i];}
    auto host=prepare_def2(atoms,charge,radial_order);
    size_t n=host.orbitals.size(),h=host.nsph;
    // Dense matrices, eigensolver workspace, quadrature, plus the simultaneously live displaced grid.
    size_t bytes=(48ULL<<20)+8*(16*n*n+9*h*h+6*n*h+12*n*128+3*host.points_xyzw.size());
    Device dev(bytes);auto m=upload(dev,host);auto& ar=dev.arena();
    auto *d=ar.alloc<double>(n*n),*w=ar.alloc<double>(n*n),*grad=ar.alloc<double>(3*nat);
    auto result=molecular_scf(dev,m,d,w);
    *iterations=result.iterations;
    LDFT_REQUIRE(result.converged,"molecular SCF did not converge, density rms "<<result.density_rms);
    double e=result.energy+molecular_d3(dev,m.atoms,nat,grad);
    if(forces){
      ee_gradient(dev,m,host.ao_to_atom,d,grad);
      std::vector<double> g(3*nat);dev.download(g.data(),grad,g.size()*sizeof(double));
      constexpr double step=1e-4;
      for(int i=0;i<nat;++i)for(int k=0;k<3;++k){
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
