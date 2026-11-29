#include "molecular_setup.hpp"
#include "molecular_tables.hpp"
#include "core/error.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
namespace ldft::molecular {
namespace {
double distance(const double* a,const double* b) {
  return std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
}
struct Block { int row,col,l; };
void build_grid(GaussianMolecule& m,int nr) {
  int n=m.nuclei.size();
  std::vector<double> dist(n*n);
  for(int i=0;i<n;++i)for(int j=0;j<i;++j) {
    dist[i*n+j]=dist[j*n+i]=distance(m.nuclei[i].center,m.nuclei[j].center);
  }
  std::vector<double> radii(n),part(n);
  for(int ir=0;ir<nr;++ir){
    // Gauss-Legendre on [0,1] followed by r=x/(1-x).
    double z=std::cos(std::numbers::pi*(ir+.75)/(nr+.5)),deriv=0;
    for(int it=0;it<20;++it){
      double p0=1,p1=z;
      for(int k=2;k<=nr;++k){double p=((2*k-1)*z*p1-(k-1)*p0)/k;p0=p1;p1=p;}
      deriv=nr*(p0-z*p1)/(1-z*z);
      double dz=p1/deriv;z-=dz;if(std::abs(dz)<2e-15) break;
    }
    double x=.5*(1+z),r=x/(1-x);
    double wr=4*std::numbers::pi*r*r/((1-z*z)*deriv*deriv*(1-x)*(1-x));
    for(int owner=0;owner<n;++owner) for(int k=0;k<434;++k){
      const double* dir=data::angular434+4*k;
      double pos[3];for(int j=0;j<3;++j) pos[j]=m.nuclei[owner].center[j]+r*dir[j];
      for(int j=0;j<n;++j)radii[j]=distance(pos,m.nuclei[j].center);
      std::fill(part.begin(),part.end(),1.);
      for(int i=0;i<n;++i)for(int j=0;j<i;++j){
        double mu=std::clamp((radii[i]-radii[j])/dist[i*n+j],-1.,1.);
        for(int t=0;t<3;++t)mu=.5*(3-mu*mu)*mu;
        part[i]*=.5*(1-mu);part[j]*=.5*(1+mu);
      }
      if(part[owner]==0.)continue;
      double sum=0;for(double v:part)sum+=v;
      m.points_xyzw.insert(m.points_xyzw.end(),{pos[0],pos[1],pos[2],wr*dir[3]*part[owner]/sum});
      m.grid_owner.push_back(owner);
    }
  }
}
}
GaussianMolecule prepare_def2(const std::vector<Nucleus>& atoms,int charge,int nr) {
  LDFT_REQUIRE(!atoms.empty() && nr>=2 && nr<=256,"invalid atomic grid");
  GaussianMolecule m; m.nuclei=atoms; std::vector<Block> blocks; int electrons=-charge;
  for(int i=0;i<int(atoms.size());++i){
    const auto& a=atoms[i];
    LDFT_REQUIRE(a.charge==1 || a.charge==6 || a.charge==7 || a.charge==8,"CHNO def2-TZVPPD required");
    electrons+=static_cast<int>(a.charge);
    for(int j=0;j<i;++j){ double r=distance(a.center,atoms[j].center);
      LDFT_REQUIRE(r>1e-10 && std::isfinite(r),"invalid internuclear distance");
      m.nuclear_repulsion+=a.charge*atoms[j].charge/r;
    }
    for(auto& shell:data::shells)if(shell[0]==a.charge){
      int l=shell[1],first=m.primitives.size();
      for(int k=0;k<shell[3];++k){auto* p=data::primitives+2*(shell[2]+k);m.primitives.push_back({p[0],p[1]});}
      blocks.push_back({static_cast<int>(m.orbitals.size()),m.nsph,l});
      for(int x=l;x>=0;--x)for(int y=l-x;y>=0;--y){
        m.orbitals.push_back({{a.center[0],a.center[1],a.center[2]},{x,y,l-x-y},first,shell[3]});
        m.ao_to_atom.push_back(i);
      }
      m.nsph+=2*l+1;
    }
  }
  LDFT_REQUIRE(electrons>0 && electrons%2==0 && electrons/2<=m.nsph,"closed-shell electron count required");
  m.nocc=electrons/2;
  auto n=m.orbitals.size();m.transform.assign(n*m.nsph,0.);
  for(auto b:blocks){
    int nc=(b.l+1)*(b.l+2)/2,ns=2*b.l+1;
    for(int i=0;i<nc;++i)for(int j=0;j<ns;++j)
      m.transform[(b.col+j)*n+b.row+i]=data::transform[b.l][i*ns+j];
  }
  build_grid(m,nr);
  return m;
}
}
