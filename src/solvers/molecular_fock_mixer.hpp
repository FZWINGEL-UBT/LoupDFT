#pragma once
#include "core/device.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <vector>

namespace ldft::molecular {
// Anderson mixing of the fixed-point map F_in -> F[D(F_in)] in one fixed AO basis.
// Host history bounds device scratch; the raw Fock is retained for a final stationarity check.
class MolecularFockMixer {
  static constexpr int limit=6;
  struct Entry { std::vector<double> f,r; };
  std::deque<Entry> history;
  std::array<std::array<double,limit>,limit> gram{};
  std::vector<double> input;
public:
  void mix(Device& dev,double* f,const double* previous,size_t nn,
           const double* residual=nullptr,size_t residual_size=0){
    if(history.size()==limit){
      history.pop_front();
      for(int i=0;i<limit-1;++i)for(int j=0;j<limit-1;++j)gram[i][j]=gram[i+1][j+1];
    }
    history.emplace_back();
    auto& last=history.back();
    if(!residual)residual_size=nn;
    last.f.resize(nn);last.r.resize(residual_size);input.resize(nn);
    dev.download(last.f.data(),f,nn*sizeof(double));
    if(residual)dev.download(last.r.data(),residual,residual_size*sizeof(double));
    else{
      dev.download(input.data(),previous,nn*sizeof(double));
      for(size_t i=0;i<nn;++i)last.r[i]=last.f[i]-input[i];
    }
    int m=int(history.size());
    for(int j=0;j<m;++j){
      double dot=0.;
      for(size_t i=0;i<residual_size;++i)dot+=last.r[i]*history[j].r[i];
      gram[m-1][j]=gram[j][m-1]=dot;
    }
    // Minimize ||sum c_i r_i||^2 subject to sum c_i=1.
    double a[limit+1][limit+2]{},scale=0.;
    for(int i=0;i<m;++i)scale=std::max(scale,gram[i][i]);
    bool ok=m>=2 && std::isfinite(scale) && scale>0;
    if(ok){
      for(int i=0;i<m;++i){
        for(int j=0;j<m;++j)a[i][j]=gram[i][j]/scale;
        a[i][i]+=1e-13;a[i][m]=a[m][i]=1.;
      }
      a[m][m+1]=1.;
      for(int j=0;j<=m && ok;++j){
        int p=j;for(int i=j+1;i<=m;++i)if(std::abs(a[i][j])>std::abs(a[p][j]))p=i;
        if(std::abs(a[p][j])<1e-15){ok=false;break;}
        for(int k=j;k<m+2;++k)std::swap(a[p][k],a[j][k]);
        double pivot=a[j][j];for(int k=j;k<m+2;++k)a[j][k]/=pivot;
        for(int i=0;i<=m;++i)if(i!=j){
          double v=a[i][j];for(int k=j;k<m+2;++k)a[i][k]-=v*a[j][k];
        }
      }
      double norm=0.;for(int i=0;i<m;++i)norm+=std::abs(a[i][m+1]);
      ok=ok && std::isfinite(norm) && norm<=12.;
    }
    if(ok){
      std::fill(input.begin(),input.end(),0.);
      for(int i=0;i<m;++i){
        double c=a[i][m+1];for(size_t k=0;k<nn;++k)input[k]+=c*history[i].f[k];
      }
    }else if(m==1)input=last.f;
    else{
      if(residual)dev.download(input.data(),previous,nn*sizeof(double));
      for(size_t k=0;k<nn;++k)input[k]=.5*(input[k]+last.f[k]);
    }
    dev.upload(f,input.data(),nn*sizeof(double));
  }
  void restore_raw(Device& dev,double* f){
    auto& raw=history.back().f;dev.upload(f,raw.data(),raw.size()*sizeof(double));
  }
  void reset(){history.clear();gram={};}
};
}
