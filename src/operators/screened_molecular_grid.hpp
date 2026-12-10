#pragma once
#include "core/device.hpp"
#include "crystal/molecular_tiles.hpp"

namespace ldft::molecular {
void screened_xc_grid(Device& dev,const GridTiles& tiles,const int* indices,
                      const Gaussian* basis,int n,const Primitive* primitives,const double* points,
                      const double* occupied,int nocc,double* energy,double* potential,
                      const Nucleus* atoms=nullptr,int nat=0,const int* ao_owner=nullptr,
                      const int* grid_owner=nullptr,double* gradient=nullptr,bool polish=false);
void screened_xc_grid_anchor(Device& dev,const GridTiles& tiles,const int* indices,
                      const Gaussian* basis,int n,const Primitive* primitives,const double* points,
                      const double* occupied,int nocc,double* energy,double* potential,
                      const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,double* gradient,bool polish,double* save_weights,const double* base_weights);
void screened_xc_grid_anchor(Device& dev,const GridTiles& tiles,const int* indices,
                      const Gaussian* basis,int n,const Primitive* primitives,const double* points,
                      const double* occupied,int nocc,double* energy,double* potential,
                      const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,double* gradient,bool polish,double* save_weights,const double* base_weights,bool occupied_action);
}

