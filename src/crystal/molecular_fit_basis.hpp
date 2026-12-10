#pragma once
#include "crystal/molecular_setup.hpp"
#include "crystal/molecular_fit_tables.hpp"
#include "crystal/molecular_jfit_tables.hpp"
#include "numerics/molecular_fit_integrals.hpp"
#include <algorithm>
#include <iterator>
#include <cmath>
#include <map>
#include <numeric>
#include <tuple>
namespace ldft::molecular {
inline std::vector<int> group_derivative_pairs(const GaussianMolecule& m,const std::vector<int>& pairs){
  using Shape=std::tuple<int,int,int,int,bool>;
  std::map<Shape,std::vector<int>> groups;
  for(int p:pairs){
    const int a=int((std::sqrt(8.*p+1)-1)*.5),b=int(p-static_cast<long long>(a)*(a+1)/2);
    const auto& x=m.orbitals[a];const auto& y=m.orbitals[b];
    const int lx=x.power[0]+x.power[1]+x.power[2],ly=y.power[0]+y.power[1]+y.power[2];
    groups[{x.count,y.count,lx,ly,m.ao_to_atom[a]==m.ao_to_atom[b]}].push_back(p);
  }
  std::vector<int> ordered;ordered.reserve(pairs.size());
  for(const auto& group:groups)ordered.insert(ordered.end(),group.second.begin(),group.second.end());
  return ordered;
}
struct FitBasis {
  std::vector<Gaussian> gaussian;
  std::vector<Primitive> primitives;
  std::vector<FitTerm> terms;
  std::vector<FitFunction> functions;
  std::vector<int> owner;
  int constant;
  std::vector<int> evaluation_order() const {
    std::vector<int> order(functions.size());
    std::iota(order.begin(),order.end(),0);
    auto signature=[&](int row){
      const auto& f=functions[row];
      const auto& g=gaussian[terms[f.first].gaussian];
      return std::make_tuple(f.count,g.count,g.power[0],g.power[1],g.power[2]);
    };
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return signature(a)<signature(b);});
    return order;
  }
  explicit FitBasis(const GaussianMolecule& m,bool compact_long=false,bool coulomb=false) : gaussian(m.orbitals), primitives(m.primitives) {
    constant=gaussian.size();
    gaussian.push_back({{0,0,0},{0,0,0},int(primitives.size()),1});
    primitives.push_back({0.,1.});
    auto append=[&](const auto& atom,int atom_id,const auto& ps,const auto& shells,const auto& terms_data){
      int offset=primitives.size();
      for(auto& p:ps) primitives.push_back({p[0],p[1]});
      for(auto& f:shells) if(f[0]==atom.charge) {
        if(compact_long && !std::binary_search(std::begin(fit_data::long_range_shells),
             std::end(fit_data::long_range_shells),f[1]))continue;
        owner.push_back(atom_id);
        functions.push_back({int(terms.size()),f[4]});
        for(int j=f[3];j<f[3]+f[4];++j) {
          auto& t=terms_data[j];
          terms.push_back({int(gaussian.size()),t[3]});
          gaussian.push_back({{atom.center[0],atom.center[1],atom.center[2]},
                              {int(t[0]),int(t[1]),int(t[2])},offset+f[1],f[2]});
        }
      }
    };
    for(int i=0;i<int(m.nuclei.size());++i){
      if(coulomb)append(m.nuclei[i],i,jfit_data::primitives,jfit_data::shells,jfit_data::terms);
      else append(m.nuclei[i],i,fit_data::primitives,fit_data::shells,fit_data::terms);
    }
  }
};
}

