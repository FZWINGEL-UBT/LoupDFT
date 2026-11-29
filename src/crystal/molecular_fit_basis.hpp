#pragma once
#include "crystal/molecular_setup.hpp"
#include "crystal/molecular_fit_tables.hpp"
#include "numerics/molecular_fit_integrals.hpp"
namespace ldft::molecular {
struct FitBasis {
  std::vector<Gaussian> gaussian;
  std::vector<Primitive> primitives;
  std::vector<FitTerm> terms;
  std::vector<FitFunction> functions;
  std::vector<int> owner;
  int constant;
  explicit FitBasis(const GaussianMolecule& m) : gaussian(m.orbitals), primitives(m.primitives) {
    constant=gaussian.size();
    gaussian.push_back({{0,0,0},{0,0,0},int(primitives.size()),1});
    primitives.push_back({0.,1.});
    for(const auto& atom:m.nuclei) {
      int offset=primitives.size();
      for(auto& p:fit_data::primitives) primitives.push_back({p[0],p[1]});
      for(auto& f:fit_data::shells) if(f[0]==atom.charge) {
        owner.push_back(int(&atom-m.nuclei.data()));
        functions.push_back({int(terms.size()),f[4]});
        for(int j=f[3];j<f[3]+f[4];++j) {
          auto& t=fit_data::terms[j];
          terms.push_back({int(gaussian.size()),t[3]});
          gaussian.push_back({{atom.center[0],atom.center[1],atom.center[2]},
                              {int(t[0]),int(t[1]),int(t[2])},offset+f[1],f[2]});
        }
      }
    }
  }
};
}

