#include "solvers/molecular_fit.hpp"
#include "solvers/molecular_scf.hpp"
#include "crystal/molecular_fit_basis.hpp"
#include <array>
#include <chrono>
#include <cstdio>

namespace ldft::molecular {
namespace {
template<class T> T* upload_seed(Device& dev,const std::vector<T>& values){
  auto* ptr=dev.arena().alloc<T>(values.size());
  dev.upload(ptr,values.data(),values.size()*sizeof(T));
  return ptr;
}
}
std::vector<double> nested_pbe_guess(const GaussianMolecule& target,bool extra_radial){
  const auto started=std::chrono::steady_clock::now();
  GaussianMolecule small;
  small.nuclei=target.nuclei;
  small.primitives=target.primitives;
  small.nocc=target.nocc;
  small.nuclear_repulsion=target.nuclear_repulsion;
  std::vector<int> parent,cart;
  std::vector<std::array<int,5>> shells(small.nuclei.size());
  int spherical=0;
  for(int first=0;first<int(target.orbitals.size());){
    const auto& ao=target.orbitals[first];
    const int l=ao.power[0]+ao.power[1]+ao.power[2],atom=target.ao_to_atom[first];
    const int ordinal=shells.at(atom).at(l)++,nc=(l+1)*(l+2)/2,ns=2*l+1;
    const bool hydrogen=small.nuclei[atom].charge==1;
    int retained=0;
    if(l==0)retained=(hydrogen?2:4)+int(extra_radial);
    if(l==1 && !hydrogen)retained=2+int(extra_radial);
    const bool keep=ordinal<retained;
    if(keep){
      for(int i=0;i<nc;++i){
        cart.push_back(first+i);
        small.orbitals.push_back(target.orbitals[first+i]);
        small.ao_to_atom.push_back(atom);
      }
      for(int i=0;i<ns;++i)parent.push_back(spherical+i);
    }
    first+=nc;spherical+=ns;
  }
  LDFT_REQUIRE(spherical==target.nsph,"unexpected target shell layout for nested guess");
  small.nsph=parent.size();
  const size_t n=cart.size(),h=parent.size(),no=target.nocc;
  small.transform.resize(n*h);
  for(size_t col=0;col<h;++col)for(size_t row=0;row<n;++row)
    small.transform[row+n*col]=target.transform[cart[row]+size_t(parent[col])*target.orbitals.size()];
  build_device_seed_grid(small,20);
  const size_t aux=FitBasis(small,false,true).functions.size();
  const size_t bytes=(64ULL<<20)+8*(24*n*n+8*n*no+5*aux*aux+4*1024*aux+16*n*128+small.points_xyzw.size());
  Device dev(bytes);
  configure_molecular_blas(dev);
  auto& ar=dev.arena();
  MoleculeView view{upload_seed(dev,small.orbitals),upload_seed(dev,small.primitives),upload_seed(dev,small.nuclei),
      upload_seed(dev,small.transform),upload_seed(dev,small.points_xyzw),int(n),int(h),int(small.nuclei.size()),
      int(small.grid_owner.size()),int(no),small.nuclear_repulsion};
  auto* d=ar.alloc<double>(n*n);auto* w=ar.alloc<double>(n*n);auto* occupied=ar.alloc<double>(n*no);
  MolecularFit fit(dev,small,1e-12,false,MolecularFit::Purpose::seed_coulomb);
  const auto result=molecular_seed_pbe_scf(dev,view,d,w,fit,occupied,parent);
  if(std::getenv("LOUPDFT_FIT_TIMING"))
    std::fprintf(stderr,"nested PBE guess %zu basis %d steps converged %d seconds %.3f\n",h,result.iterations,
        int(result.converged),std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count());
  if(!result.converged)return {};
  std::vector<double> coeff(n*no),lifted(size_t(target.nsph)*no);
  dev.download(coeff.data(),occupied,coeff.size()*sizeof(double));
  // Retained s/p columns each have a single Cartesian component.
  for(size_t col=0;col<h;++col){
    size_t row=n;
    for(size_t i=0;i<n;++i)if(small.transform[i+n*col]!=0.){
      LDFT_REQUIRE(row==n,"nonseparable s/p seed transform");row=i;
    }
    LDFT_REQUIRE(row<n,"empty seed transform column");
    for(size_t b=0;b<no;++b)lifted[parent[col]+size_t(target.nsph)*b]=coeff[row+n*b]/small.transform[row+n*col];
  }
  return lifted;
}
}
