#include "molecular_tiles.hpp"
#include "core/error.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace ldft::molecular {
namespace {
constexpr int tile_size=128;
double support_radius(const Gaussian& ao,const std::vector<Primitive>& primitives,double tolerance){
  const int l=ao.power[0]+ao.power[1]+ao.power[2];
  // For r>=1 each primitive's value, each Cartesian gradient, and each Hessian
  // component are bounded by |c|*A*r^(l+2)*exp(-alpha*r^2). Search on the
  // decreasing side of every term, including contracted and diffuse primitives.
  double lo=1.;
  for(int j=ao.first;j<ao.first+ao.count;++j)
    lo=std::max(lo,std::sqrt((l+2)/(2*primitives[j].exponent)));
  auto bound=[&](double r){
    double v=0;
    for(int j=ao.first;j<ao.first+ao.count;++j){
      const auto p=primitives[j];
      double a=p.exponent;
      double A=1.+l+l*(l-1)+2*a*(2*l+2)+4*a*a;
      v+=std::abs(p.coefficient)*A*std::pow(r,l+2)*std::exp(-a*r*r);
    }
    return v;
  };
  double hi=lo;
  while(bound(hi)>tolerance)hi*=2;
  for(int j=0;j<40;++j){double mid=(lo+hi)*.5;if(bound(mid)>tolerance)lo=mid;else hi=mid;}
  return hi;
}
}
GridTiles prepare_grid_tiles(GaussianMolecule& m,double tolerance){
  LDFT_REQUIRE(std::isfinite(tolerance) && tolerance>0,"invalid grid screening tolerance");
  std::vector<double> radius2;
  for(const auto& ao:m.orbitals){
    double r=support_radius(ao,m.primitives,tolerance);
    radius2.push_back(r*r);
  }
  const int points=m.points_xyzw.size()/4;
  std::vector<int> order(points);std::iota(order.begin(),order.end(),0);
  GridTiles result;
  auto visit=[&](auto&& self,int first,int last)->void{
    std::array<double,3> low,high;
    std::copy_n(&m.points_xyzw[4LL*order[first]],3,low.begin());high=low;
    for(int i=first+1;i<last;++i)for(int k=0;k<3;++k){
      double x=m.points_xyzw[4LL*order[i]+k];low[k]=std::min(low[k],x);high[k]=std::max(high[k],x);
    }
    if(last-first>tile_size){
      int axis=0;
      for(int k=1;k<3;++k)if(high[k]-low[k]>high[axis]-low[axis])axis=k;
      int tiles=(last-first+tile_size-1)/tile_size,mid=first+(tiles/2)*tile_size;
      std::nth_element(order.begin()+first,order.begin()+mid,order.begin()+last,[&](int i,int j){
        double x=m.points_xyzw[4LL*i+axis],y=m.points_xyzw[4LL*j+axis];
        return x==y?i<j:x<y;
      });
      self(self,first,mid);self(self,mid,last);return;
    }
    const auto start=result.basis.size();
    for(size_t j=0;j<m.orbitals.size();++j){
      double dist2=0;
      for(int k=0;k<3;++k){
        double x=m.orbitals[j].center[k],dx=std::max({0.,low[k]-x,x-high[k]});dist2+=dx*dx;
      }
      if(dist2<=radius2[j])result.basis.push_back(j);
    }
    int active=result.basis.size()-start;
    result.tiles.push_back({first,last-first,active,start});
    result.largest=std::max(result.largest,active);
  };
  if(points)visit(visit,0,points);
  std::vector<double> coords(m.points_xyzw.size());
  std::vector<int> owners(points);
  for(int i=0;i<points;++i){
    std::copy_n(&m.points_xyzw[4LL*order[i]],4,&coords[4LL*i]);owners[i]=m.grid_owner[order[i]];
  }
  m.points_xyzw.swap(coords);m.grid_owner.swap(owners);
  return result;
}
}

