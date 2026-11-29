#pragma once
#include "core/device.hpp"
#include "crystal/molecular_setup.hpp"
#include <cstdio>
#include <memory>
namespace ldft::molecular {
// Opt-in cuBLAS double-precision emulation for the native molecular DF path.
void configure_molecular_blas(Device& dev);
class MolecularFit {
  Device& dev;
  int n,occ,aux;
  std::vector<int> pairs;
public:
  struct Close { void operator()(FILE* f) const { if(f) std::fclose(f); } };
  using File=std::unique_ptr<FILE,Close>;
  struct Channel { File factors; int rows=0; };
  Channel channels[2];
public:
  Channel factor(const GaussianMolecule&,double omega,bool inverse);
  MolecularFit(Device&,const GaussianMolecule&,double pair_tol);
  void build(const double* density,const double* occupied,double* j,double* k);
  void gradient(const GaussianMolecule&,const double* density,const double* occupied,double* grad);
};
}

