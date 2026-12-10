#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace ldft::molecular {
// Bound each omitted three-center derivative on every atom it can affect.
inline double charge_screen_cutoff(const std::vector<double>& primary,const std::vector<int>& pairs,
                                   const std::vector<int>& owners,const std::vector<double>& aux,
                                   const std::vector<int>& aux_owner,int atoms,double budget){
  if(primary.empty() || aux.empty() || !(budget>0.))return 0.;
  for(double x:primary)if(!(x>=0.) || !std::isfinite(x))return 0.;
  for(double x:aux)if(!(x>=0.) || !std::isfinite(x))return 0.;
  std::vector<int> order(primary.size()),left(primary.size()),right(primary.size());
  std::iota(order.begin(),order.end(),0);
  std::sort(order.begin(),order.end(),[&](int a,int b){return primary[a]>primary[b];});
  for(size_t i=0;i<pairs.size();++i){
    const int a=int((std::sqrt(8.*pairs[i]+1)-1)*.5);
    const int b=int(pairs[i]-static_cast<long long>(a)*(a+1)/2);
    left[i]=owners[a];right[i]=owners[b];
  }
  std::vector<int> aux_order(aux.size());std::iota(aux_order.begin(),aux_order.end(),0);
  std::sort(aux_order.begin(),aux_order.end(),[&](int a,int b){return aux[a]<aux[b];});
  std::vector<long double> prefix(aux.size()+1);
  for(size_t i=0;i<aux.size();++i)prefix[i+1]=prefix[i]+aux[aux_order[i]];
  auto fits=[&](double cutoff){
    std::vector<long double> error(atoms);
    size_t n=0;
    for(int i:order){
      while(n<aux.size() && primary[i]*aux[aux_order[n]]<=cutoff)++n;
      const auto mass=primary[i]*prefix[n];
      error[left[i]]+=mass;
      if(left[i]!=right[i])error[right[i]]+=mass;
    }
    size_t next=order.size();long double sum=0.;
    for(auto it=aux_order.rbegin();it!=aux_order.rend();++it){
      while(next && primary[order[next-1]]*aux[*it]<=cutoff)sum+=primary[order[--next]];
      error[aux_owner[*it]]+=aux[*it]*sum;
    }
    return *std::max_element(error.begin(),error.end())<=budget;
  };
  double low=0.,high=budget;
  // Each discarded term is charged at most twice to any one atom.
  double seed=budget/(2.*primary.size()*aux.size());
  if(seed>0. && fits(seed))low=seed;
  for(int iter=0;iter<35;++iter){
    double mid=low>0.?std::sqrt(low)*std::sqrt(high):.5*high;
    if(fits(mid))low=mid;else high=mid;
  }
  return low;
}
}