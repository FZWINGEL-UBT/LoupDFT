#pragma once
#include <vector>
namespace ldft::molecular {
bool level3_grid_requested();
std::vector<double> level3_atom_points(int charge);
}
