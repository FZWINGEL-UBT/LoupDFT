#include "molecular_level3.hpp"
#include "molecular_level3_tables.hpp"
#include <cstdlib>
#include <cstring>
#include <span>

namespace ldft::molecular {
bool level3_grid_requested(){
  const char* mode=std::getenv("LOUPDFT_MOLECULAR_XC_GRID");
  return mode && std::strcmp(mode,"becke3")==0;
}
std::vector<double> level3_atom_points(int charge){
  using namespace level3;
  std::span<const Shell> shells;
  switch(charge){
    case 1: shells=shells1;break;
    case 6: shells=shells6;break;
    case 7: shells=shells7;break;
    default: shells=shells8;break;
  }
  std::vector<double> points;
  for(auto s:shells){
    auto dirs=s.directions==50?dirs50:s.directions==86?dirs86:s.directions==266?dirs266:dirs302;
    for(int k=0;k<s.directions;++k){
      for(int axis=0;axis<3;++axis)points.push_back(s.radius*dirs[k][axis]);
      points.push_back(s.weight*dirs[k][3]);
    }
  }
  return points;
}
}
