#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include "core/device.hpp"
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
// The positive Coulomb and erf kernels obey the same full-range Schwarz bound.
// A quartet is omitted only if its bound is below tol (in Hartree per integral).
class QuartetList {
  struct Pair { double bound; int a,b; };
  std::vector<Pair> pairs_;
  double tolerance_;
 public:
  QuartetList(Device& dev,const Gaussian* g,const Primitive* p,int n,double tol):tolerance_(tol){
    LDFT_REQUIRE(std::isfinite(tol) && tol>=0,"invalid molecular integral tolerance");
    ArenaScope scope(dev.arena());
    size_t count=size_t(n)*(n+1)/2;
    std::vector<double> bounds;
    if(tol>0){
      auto* d=dev.arena().alloc<double>(count);
      LDFT_CUDA(schwarz_bounds(dev.stream(),g,p,n,d));
      bounds.resize(count);dev.download(bounds.data(),d,count*sizeof(double));
    }
    double largest=tol>0?*std::max_element(bounds.begin(),bounds.end()):1;
    for(int a=0;a<n;++a)for(int b=0;b<=a;++b){
      double bound=tol>0?bounds[size_t(a)*(a+1)/2+b]:1;
      if(bound*largest>=tol)pairs_.push_back({bound,a,b});
    }
    if(tol>0)std::stable_sort(pairs_.begin(),pairs_.end(),[](Pair a,Pair b){return a.bound>b.bound;});
  }
  template<class Consume> void batches(Device& dev,Consume consume)const {
    constexpr int cap=4096;
    ArenaScope scope(dev.arena());
    Quartet* gpu=dev.arena().alloc<Quartet>(cap);
    std::vector<Quartet> batch;batch.reserve(cap);
    auto flush=[&](){
      if(batch.empty())return;
      dev.upload(gpu,batch.data(),batch.size()*sizeof(Quartet));
      consume(gpu,int(batch.size()));batch.clear();
    };
    for(size_t i=0;i<pairs_.size();++i){
      auto a=pairs_[i];
      for(size_t j=0;j<=i;++j){
        auto b=pairs_[j];
        if(a.bound*b.bound<tolerance_)break;
        batch.push_back({a.a,a.b,b.a,b.b});
        if(batch.size()==cap)flush();
      }
    }
    flush();
  }
};
}
