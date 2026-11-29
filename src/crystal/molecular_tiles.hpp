#pragma once
#include "crystal/molecular_setup.hpp"
#include <cstddef>

namespace ldft::molecular {
struct GridTile {
  int point, count, active;
  std::size_t first_basis;
};
struct GridTiles {
  std::vector<GridTile> tiles;
  std::vector<int> basis;
  int largest=0;
};
// Reorders grid coordinates, weights and owners together; preserves all quadrature points.
GridTiles prepare_grid_tiles(GaussianMolecule& molecule,double tolerance);
}

