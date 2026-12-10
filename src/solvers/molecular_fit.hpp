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
  int n,occ;
  const Gaussian* fourier_basis=nullptr;
  const Primitive* fourier_primitives=nullptr;
  const int* fourier_owners=nullptr;
  void add_fourier_exchange(const double*,double*,double*,bool coarse=false);
  bool compact_long=false;
  std::vector<int> pairs;
public:
  struct Close { void operator()(FILE* f) const { if(f) std::fclose(f); } };
  using File=std::unique_ptr<FILE,Close>;
  struct Channel {
    File factors;
    bool narrow=false;
    int rows=0;
    int auxiliary_size=0;
    std::vector<double> inverse_sqrt_columns;  // U[:, retained] / sqrt(lambda), column major
    File precise_factors;
    int precise_rows=0;
    bool raw_charge=false;  // Unrotated FP64 integrals, contiguous auxiliary columns per AO pair.
  };
  Channel channels[2];
private:
  Channel coulomb;
  size_t factor_ram_remaining=0;
  std::vector<double> charge_metric_norms;
  double charge_force_budget=0.;
  void coulomb_gradient(const GaussianMolecule&,const double*,double*,const std::vector<int>&);
public:
  bool uses_fourier() const { return fourier_basis!=nullptr; }
  bool has_separate_coulomb() const { return coulomb.rows!=0; }
  void build_coulomb(const double* density,double* j);
public:
  Channel factor(const GaussianMolecule&,double omega,bool keep_transform,bool charge_basis=false);
  File occupied_coefficients(const Channel&,const double* occupied);
  enum class Purpose { hybrid, seed_coulomb };
  MolecularFit(Device&,const GaussianMolecule&,double pair_tol,bool need_gradient=true);
  MolecularFit(Device&,const GaussianMolecule&,double pair_tol,bool need_gradient,Purpose);
  void build(const double* density,const double* occupied,double* j,double* k,bool single_exchange=false,bool coarse_fourier=false,bool tensor_exchange=false);
  // Compress the RI exchange operator to its exact action on occupied columns for early SCF.
  void build(const double* density,const double* occupied,double* j,double* k,bool single_exchange,
             bool coarse_fourier,bool tensor_exchange,bool compress_ri);
  void gradient(const GaussianMolecule&,const double* density,const double* occupied,double* grad);
};
}

