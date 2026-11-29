#include "molecular_d3.hpp"
#include "core/parallel_for.cuh"
#include "molecular_d3_tables.hpp"
namespace ldft::molecular {
namespace {
__device__ int type(double z) { return z==1?0:z==6?1:z==7?2:3; }
__device__ double separation(const Nucleus& a,const Nucleus& b,double* delta) {
  double rr=0;for(int k=0;k<3;++k){delta[k]=a.center[k]-b.center[k];rr+=delta[k]*delta[k];}
  return sqrt(rr);
}
__device__ double count(int a,int b,double r){
  return 1/(1+exp(16*(1-(d3data::rcov[a]+d3data::rcov[b])/r)));
}
}
double molecular_d3(Device& dev,const Nucleus* atoms,int n,double* grad){
  LDFT_REQUIRE(n>0,"D3 requires atoms");
  ArenaScope scope(dev.arena());auto& ar=dev.arena();
  double *weights=ar.alloc<double>(5*n),*dw=ar.alloc<double>(5*n),
         *dcn=ar.alloc_zero<double>(n),*energy=ar.alloc_zero<double>(1);
  dev.zero(grad,sizeof(double)*3*n);
  parallel_for(dev,n,[=] __device__(i64 i){
    int a=type(atoms[i].charge);double cn=0;
    for(int j=0;j<n;++j)if(i!=j){
      double vec[3],r=separation(atoms[i],atoms[j],vec);
      if(r<40)cn+=count(a,type(atoms[j].charge),r);
    }
    double maxlog=-1e300,sum=0,avg=0;
    for(int t=0;t<d3data::nref[a];++t){
      double diff=d3data::cnref[5*a+t]-cn;
      weights[5*i+t]=-4*diff*diff; maxlog=fmax(maxlog,weights[5*i+t]);
      dw[5*i+t]=8*diff;
    }
    for(int t=0;t<d3data::nref[a];++t){
      double w=exp(weights[5*i+t]-maxlog);weights[5*i+t]=w;sum+=w;avg+=w*dw[5*i+t];
    }
    for(int t=0;t<d3data::nref[a];++t){
      weights[5*i+t]/=sum;dw[5*i+t]=weights[5*i+t]*(dw[5*i+t]-avg/sum);
    }
  });
  parallel_for(dev,i64(n)*n,[=] __device__(i64 ij){
    int i=ij/n,j=ij%n;if(i<=j)return;
    double vec[3],r=separation(atoms[i],atoms[j],vec);if(r>=60)return;
    int a=type(atoms[i].charge),b=type(atoms[j].charge);
    double c6=0,di=0,dj=0;
    for(int t=0;t<d3data::nref[a];++t)for(int u=0;u<d3data::nref[b];++u){
      double c=d3data::c6[((a*4+b)*5+t)*5+u];
      c6+=weights[5*i+t]*weights[5*j+u]*c;
      di+=dw[5*i+t]*weights[5*j+u]*c;dj+=weights[5*i+t]*dw[5*j+u]*c;
    }
    double ratio=3*d3data::r2r4[a]*d3data::r2r4[b],r0=.566*sqrt(ratio)+3.128;
    double r6=pow(r,6.),r8=r6*r*r,b6=1/(r6+pow(r0,6.)),b8=1/(r8+pow(r0,8.));
    double s8=.3908*ratio,f=b6+s8*b8;
    atomicAdd(energy,-c6*f);atomicAdd(dcn+i,-di*f);atomicAdd(dcn+j,-dj*f);
    double dg=c6*(6*r6*b6*b6+8*s8*r8*b8*b8)/(r*r);
    for(int k=0;k<3;++k){atomicAdd(grad+3*i+k,dg*vec[k]);atomicAdd(grad+3*j+k,-dg*vec[k]);}
  });
  parallel_for(dev,i64(n)*n,[=] __device__(i64 ij){
    int i=ij/n,j=ij%n;if(i<=j)return;
    double vec[3],r=separation(atoms[i],atoms[j],vec);if(r>=40)return;
    int a=type(atoms[i].charge),b=type(atoms[j].charge);
    double f=count(a,b,r),dg=-(dcn[i]+dcn[j])*16*f*(1-f)*(d3data::rcov[a]+d3data::rcov[b])/(r*r*r);
    for(int k=0;k<3;++k){atomicAdd(grad+3*i+k,dg*vec[k]);atomicAdd(grad+3*j+k,-dg*vec[k]);}
  });
  double result;dev.download(&result,energy,sizeof(double));return result;
}
}
