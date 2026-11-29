#include "crystal/molecular_tiles.hpp"
#include "solvers/molecular_fit.hpp"
#include "operators/molecular_grid.hpp"
#include "operators/screened_molecular_grid.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
using namespace ldft;
using namespace ldft::molecular;
template<class T> void write_vec(std::ostream& out,const std::vector<T>& v){
  size_t n=v.size();out.write(reinterpret_cast<const char*>(&n),sizeof(n));out.write(reinterpret_cast<const char*>(v.data()),n*sizeof(T));
}
template<class T> void read_vec(std::istream& in,std::vector<T>& v){
  size_t n;in.read(reinterpret_cast<char*>(&n),sizeof(n));v.resize(n);in.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));
}
template<class T> T* upload_vec(Device& dev,const std::vector<T>& v){
  T* p=dev.arena().alloc<T>(v.size());dev.upload(p,v.data(),v.size()*sizeof(T));return p;
}
// Benchmark fixture is generated locally from a geometry. Each selected tile retains all original points and weights.
int main(int argc,char** argv){
  if(argc!=3)return 2;
  GaussianMolecule m;GridTiles sample;
  if(std::string(argv[1])=="prepare"){
    int nat;std::cin>>nat;std::vector<Nucleus> atoms(nat);
    for(auto& a:atoms)std::cin>>a.charge>>a.center[0]>>a.center[1]>>a.center[2];
    m=prepare_def2(atoms);auto all=prepare_grid_tiles(m,1e-14);
    std::vector<double> points;std::vector<int> owners;
    int samples=std::min<int>(128,all.tiles.size());
    for(int i=0;i<samples;++i){
      const auto& t=all.tiles[(2LL*i+1)*all.tiles.size()/(2*samples)];
      sample.tiles.push_back({int(owners.size()),t.count,t.active,sample.basis.size()});
      sample.basis.insert(sample.basis.end(),all.basis.begin()+t.first_basis,all.basis.begin()+t.first_basis+t.active);
      owners.insert(owners.end(),m.grid_owner.begin()+t.point,m.grid_owner.begin()+t.point+t.count);
      points.insert(points.end(),m.points_xyzw.begin()+4LL*t.point,m.points_xyzw.begin()+4LL*(t.point+t.count));
    }
    std::ofstream out(argv[2],std::ios::binary);out.exceptions(std::ios::badbit|std::ios::failbit);
    write_vec(out,m.nuclei);write_vec(out,m.orbitals);write_vec(out,m.primitives);write_vec(out,m.ao_to_atom);
    write_vec(out,points);write_vec(out,owners);write_vec(out,sample.tiles);write_vec(out,sample.basis);
    out.write(reinterpret_cast<char*>(&m.nocc),sizeof(m.nocc));return 0;
  }
  if(std::string(argv[1])!="run")return 2;
  std::ifstream in(argv[2],std::ios::binary);in.exceptions(std::ios::badbit|std::ios::failbit);
  read_vec(in,m.nuclei);read_vec(in,m.orbitals);read_vec(in,m.primitives);read_vec(in,m.ao_to_atom);
  read_vec(in,m.points_xyzw);read_vec(in,m.grid_owner);read_vec(in,sample.tiles);read_vec(in,sample.basis);
  in.read(reinterpret_cast<char*>(&m.nocc),sizeof(m.nocc));
  for(auto t:sample.tiles)sample.largest=std::max(sample.largest,t.active);
  int n=m.orbitals.size(),nat=m.nuclei.size();long long nn=1LL*n*n;
  Device dev((512ULL<<20)+8*(2*nn+3LL*n*m.nocc+4096LL*n));
  configure_molecular_blas(dev);
  auto* basis=upload_vec(dev,m.orbitals);auto* prim=upload_vec(dev,m.primitives);auto* atoms=upload_vec(dev,m.nuclei);
  auto* pts=upload_vec(dev,m.points_xyzw);auto* owners=upload_vec(dev,m.ao_to_atom);auto* go=upload_vec(dev,m.grid_owner);
  auto* ids=upload_vec(dev,sample.basis);
  std::vector<double> coeff(n*m.nocc);unsigned state=918731u;
  for(auto& x:coeff){state=1664525u*state+1013904223u;x=(double(state)/4294967296.-.5)/std::sqrt(n);}
  auto* c=upload_vec(dev,coeff);auto* e=dev.arena().alloc<double>(1);auto* v=dev.arena().alloc<double>(nn);
  auto* grad=dev.arena().alloc<double>(3*nat);auto* work=dev.arena().alloc<double>(128LL*(12*n+6));
  for(bool forces:{false,true}){
    double reference_energy=0.;std::vector<double> ref;
    for(bool screen:{false,true}){
      size_t len=forces?3*nat:nn;double* data=forces?grad:v;
      dev.zero(e,sizeof(double));dev.zero(data,len*sizeof(double));dev.sync();
      auto start=std::chrono::steady_clock::now();
      if(screen)screened_xc_grid(dev,sample,ids,basis,n,prim,pts,c,m.nocc,e,v,atoms,nat,owners,go,forces?grad:nullptr);
      else for(auto t:sample.tiles){
        if(forces)LDFT_CUDA(xc_force_tile(dev.blas(),basis,n,prim,atoms,nat,owners,go+t.point,pts+4LL*t.point,t.count,c,m.nocc,work,e,grad));
        else LDFT_CUDA(xc_tile(dev.blas(),basis,n,prim,pts+4LL*t.point,t.count,nullptr,work,e,v,c,m.nocc));
      }
      dev.sync();double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
      std::vector<double> result(len);double energy,maxerr=0;
      dev.download(&energy,e,sizeof(double));dev.download(result.data(),data,len*sizeof(double));
      for(double value:result)if(!std::isfinite(value))return 1;
      if(!screen){ref=std::move(result);reference_energy=energy;}
      else for(size_t i=0;i<len;++i)maxerr=std::max(maxerr,std::abs(result[i]-ref[i]));
      std::printf("atoms %d tiles %zu forces %d screen %d seconds %.6f dExc %.3g max_matrix_or_grad_delta %.3g\n",
                  nat,sample.tiles.size(),forces,screen,sec,energy-reference_energy,maxerr);std::fflush(stdout);
      if(!std::isfinite(energy)||!std::isfinite(maxerr)||maxerr>1e-8||std::abs(energy-reference_energy)>1e-8)return 1;
    }
  }
}

