#include "direct_gaussian.hpp"
#include <cmath>

namespace ldft::molecular {
namespace {
// Positive half of the 48-point Gauss-Legendre rule. Mirroring gives the full rule.
__device__ __constant__ double nodes[24] = {0.032380170962869367, 0.097004699209462697, 0.16122235606889171, 0.22476379039468905, 0.28736248735545555, 0.3487558862921607, 0.40868648199071672, 0.46690290475095841, 0.523160974722233, 0.57722472608397268, 0.6288673967765136, 0.67787237963266389, 0.72403413092381463, 0.76715903251574036, 0.80706620402944262, 0.84358826162439349, 0.87657202027424785, 0.90587913671556963, 0.93138669070655433, 0.9529877031604308, 0.97059159254624727, 0.98412458372282685, 0.99353017226635076, 0.99877100725242607};
__device__ __constant__ double weights[24] = {0.064737696812683654, 0.064466164435949824, 0.063924238584647866, 0.063114192286253729, 0.062039423159892422, 0.060704439165893603, 0.059114839698395344, 0.057277292100402916, 0.055199503699984033, 0.052890189485193438, 0.050359035553854202, 0.047616658492490242, 0.044674560856694231, 0.041545082943464547, 0.038241351065830501, 0.034777222564770394, 0.031167227832798097, 0.027426509708357034, 0.023570760839324047, 0.019616160457356056, 0.015579315722943226, 0.011477234579234614, 0.007327553901276135, 0.0031533460523098414};

struct PairAxis { double e[8]; int degree; };
__device__ PairAxis hermite(int la, int lb, double pa, double pb, double p) {
  PairAxis a{};
  a.e[0] = 1;
  for (int k=0; k<la+lb; ++k) {
    double next[8]{};
    double shift = k<la ? pa : pb;
    for (int t=0; t<=k+1; ++t) {
      if (t<=k) next[t] += shift*a.e[t];
      if (t>0) next[t] += a.e[t-1]/(2*p);
      if (t<k) next[t] += (t+1)*a.e[t+1];
    }
    for (int t=0; t<=k+1; ++t) a.e[t]=next[t];
  }
  a.degree=la+lb;
  return a;
}
struct Axis { double e[14], delta; int degree; };
__device__ double axis_factor(const Axis& a, double u) {
  double prev=1, cur=u*a.delta, v=a.e[0];
  if (a.degree) v+=a.e[1]*cur;
  for (int k=1; k<a.degree; ++k) {
    double next=u*(a.delta*cur+k*prev);
    v+=a.e[k+1]*next;
    prev=cur; cur=next;
  }
  return v;
}
__device__ double integrate(const Axis* axes, double rho, double T, double upper) {
  // Beyond T*x*x=128 the exponential tail is negligible for total degree <=12.
  if (T>128) upper=fmin(upper,sqrt(128/T));
  double value=0;
  for (int i=0;i<24;++i) {
    for (int sign=-1; sign<=1; sign+=2) {
      double x=0.5*upper*(1+sign*nodes[i]), xx=x*x, u=-2*rho*xx;
      value+=weights[i]*exp(-T*xx)*axis_factor(axes[0],u)*axis_factor(axes[1],u)*axis_factor(axes[2],u);
    }
  }
  return .5*upper*value;
}
__device__ void integrals(const Gaussian* g, const Primitive* ps, Quartet ids, double omega,
                          double& full, double& lr,int slot=-1,int axis=0,int shift=0) {
  Gaussian selected[4]={g[ids.a],g[ids.b],g[ids.c],g[ids.d]};
  int degree=0;
  if(slot>=0) {
    degree=selected[slot].power[axis];
    if(shift<0 && !degree) return;
    selected[slot].power[axis]+=shift;
  }
  const auto &a=selected[0], &b=selected[1], &c=selected[2], &d=selected[3];
  for (int ia=a.first;ia<a.first+a.count;++ia)
  for (int ib=b.first;ib<b.first+b.count;++ib)
  for (int ic=c.first;ic<c.first+c.count;++ic)
  for (int id=d.first;id<d.first+d.count;++id) {
    const auto A=ps[ia], B=ps[ib], C=ps[ic], D=ps[id];
    double p=A.exponent+B.exponent, q=C.exponent+D.exponent, rho=p*q/(p+q);
    Axis axes[3]{};
    double dist2=0, decay=0;
    for (int k=0;k<3;++k) {
      double ab=b.center[k]-a.center[k], cd=d.center[k]-c.center[k];
      double pa=B.exponent/p*ab, qc=D.exponent/q*cd;
      auto e=hermite(a.power[k],b.power[k],pa,pa-ab,p);
      auto f=hermite(c.power[k],d.power[k],qc,qc-cd,q);
      auto& ax=axes[k];
      ax.degree=e.degree+f.degree;
      ax.delta=(a.center[k]-c.center[k])+pa-qc;
      for (int i=0;i<=e.degree;++i)
        for (int j=0;j<=f.degree;++j) ax.e[i+j]+=e.e[i]*f.e[j]*(j%2 ? -1 : 1);
      dist2+=ax.delta*ax.delta;
      decay+=A.exponent*B.exponent/p*ab*ab+C.exponent*D.exponent/q*cd*cd;
    }
    double pref=34.986836655249725*exp(-decay)*A.coefficient*B.coefficient*C.coefficient*D.coefficient/(p*q*sqrt(p+q));
    if(slot>=0) {
      double exponents[4]={A.exponent,B.exponent,C.exponent,D.exponent};
      pref*=shift>0 ? 2*exponents[slot] : -degree;
    }
    full+=pref*integrate(axes,rho,rho*dist2,1);
    if (omega>0) lr+=pref*integrate(axes,rho,rho*dist2,omega/hypot(omega,sqrt(rho)));
  }
}

__device__ double overlap_axis(int la,int lb,double pa,double pb,double p) {
  // Gaussian product moments for a shifted monomial. Kinetic integrals raise lb by two.
  if (lb<0) return 0;
  double poly[9]{1};
  for (int k=0;k<la+lb;++k) {
    double shift=k<la?pa:pb;
    for (int i=k+1;i>0;--i) poly[i]=poly[i]*shift+poly[i-1];
    poly[0]*=shift;
  }
  double moment=1, sum=poly[0];
  for(int i=2;i<=la+lb;i+=2) {
    moment*=(i-1)/(2*p);
    sum+=poly[i]*moment;
  }
  return sum;
}
__global__ void one_body(const Gaussian* g,int n,const Primitive* ps,const Nucleus* atoms,
                         int nat,double* s,double* t,double* v) {
  int a=blockIdx.y*blockDim.y+threadIdx.y, b=blockIdx.x*blockDim.x+threadIdx.x;
  if(a>=n || b>a) return;
  double ov=0,kin=0,attr=0;
  for(int i=g[a].first;i<g[a].first+g[a].count;++i)
  for(int j=g[b].first;j<g[b].first+g[b].count;++j) {
    double alpha=ps[i].exponent,beta=ps[j].exponent,p=alpha+beta,decay=0;
    double center[3],z[3],lap[3];
    Axis axes[3]{};
    for(int k=0;k<3;++k) {
      double ab=g[b].center[k]-g[a].center[k],pa=beta*ab/p,pb=pa-ab;
      int la=g[a].power[k],lb=g[b].power[k];
      center[k]=g[a].center[k]+pa;
      decay+=alpha*beta*ab*ab/p;
      auto e=hermite(la,lb,pa,pb,p);
      axes[k].degree=e.degree;
      for(int l=0;l<=e.degree;++l) axes[k].e[l]=e.e[l];
      z[k]=e.e[0];
      lap[k]=lb*(lb-1)*overlap_axis(la,lb-2,pa,pb,p)
             -2*beta*(2*lb+1)*z[k]+4*beta*beta*overlap_axis(la,lb+2,pa,pb,p);
    }
    double fac=ps[i].coefficient*ps[j].coefficient*exp(-decay);
    double vol=fac*pow(3.14159265358979323846/p,1.5);
    ov+=vol*z[0]*z[1]*z[2];
    kin-=.5*vol*(lap[0]*z[1]*z[2]+lap[1]*z[0]*z[2]+lap[2]*z[0]*z[1]);
    for(int c=0;c<nat;++c) {
      double rr=0;
      for(int k=0;k<3;++k) {
        axes[k].delta=center[k]-atoms[c].center[k];
        rr+=axes[k].delta*axes[k].delta;
      }
      attr-=fac*2*3.14159265358979323846/p*atoms[c].charge*integrate(axes,p,p*rr,1);
    }
  }
  s[a*n+b]=s[b*n+a]=ov;
  t[a*n+b]=t[b*n+a]=kin;
  v[a*n+b]=v[b*n+a]=attr;
}
// Differentiate the closed-shell two-electron energy at fixed spin-summed density.
__global__ void gradient(const Gaussian* g,const Primitive* ps,const Quartet* tasks,int n,
                         const int* owner,const double* den,int nao,double omega,double sr,double lr,double* grad) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n) return;
  Quartet v=tasks[i];
  int ids[4]={v.a,v.b,v.c,v.d};
  int mult=(v.a==v.b?1:2)*(v.c==v.d?1:2)*(v.a==v.c && v.b==v.d?1:2);
  double wj=.5*mult*den[v.a*nao+v.b]*den[v.c*nao+v.d];
  double wk=-.125*mult*(den[v.a*nao+v.c]*den[v.b*nao+v.d]+den[v.a*nao+v.d]*den[v.b*nao+v.c]);
  // Translational invariance supplies the fourth center derivative exactly.
  for(int axis=0;axis<3;++axis) {
    for(int slot=0;slot<3;++slot) {
      if(owner[ids[slot]]==owner[v.d]) continue;
      double full=0,erf_eri=0;
      integrals(g,ps,v,omega,full,erf_eri,slot,axis,1);
      integrals(g,ps,v,omega,full,erf_eri,slot,axis,-1);
      double value=wj*full+wk*(sr*full+(lr-sr)*erf_eri);
      atomicAdd(grad+3*owner[ids[slot]]+axis,value);
      atomicAdd(grad+3*owner[v.d]+axis,-value);
    }
  }
}
__global__ void contract(const Gaussian* g,const Primitive* ps,const Quartet* tasks,int n,
                         const double* den,int nao,double omega,double sr,double lr,double* j,double* k) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  Quartet v=tasks[i];
  double eri=0, erf_eri=0;
  integrals(g,ps,v,omega,eri,erf_eri);
  double exch=sr*eri+(lr-sr)*erf_eri;
  int pair_swaps=v.a==v.c && v.b==v.d ? 1 : 2;
  for(int swap=0;swap<pair_swaps;++swap) {
    int a=swap?v.c:v.a, b=swap?v.d:v.b, c=swap?v.a:v.c, d=swap?v.b:v.d;
    for(int ab=0;ab<(a==b?1:2);++ab)
      for(int cd=0;cd<(c==d?1:2);++cd) {
        int m=ab?b:a,n1=ab?a:b,p=cd?d:c,q=cd?c:d;
        atomicAdd(j+m*nao+n1,eri*den[p*nao+q]);
        atomicAdd(k+m*nao+p,exch*den[n1*nao+q]);
      }
  }
}
}
cudaError_t one_electron(cudaStream_t stream,const Gaussian* g,int n,const Primitive* p,
                         const Nucleus* a,int nat,double* s,double* t,double* v) {
  if(n<=0 || nat<=0) return cudaErrorInvalidValue;
  dim3 threads(8,8),blocks((n+7)/8,(n+7)/8);
  one_body<<<blocks,threads,0,stream>>>(g,n,p,a,nat,s,t,v);
  return cudaGetLastError();
}
cudaError_t direct_jk_gradient(cudaStream_t stream,const Gaussian* g,const Primitive* ps,const Quartet* q,
                               int n,const int* owner,const double* density,int nao,double omega,
                               double sr,double lr,double* grad) {
  if(n<0 || nao<=0 || omega<0) return cudaErrorInvalidValue;
  if(!n) return cudaSuccess;
  gradient<<<1+(n-1)/64,64,0,stream>>>(g,ps,q,n,owner,density,nao,omega,sr,lr,grad);
  return cudaGetLastError();
}
cudaError_t direct_jk(cudaStream_t stream,const Gaussian* g,const Primitive* ps,const Quartet* tasks,
                      int n,const double* den,int nao,double omega,double sr,double lr,double* j,double* k) {
  if(n<0 || nao<=0 || omega<0) return cudaErrorInvalidValue;
  if(!n) return cudaSuccess;
  contract<<<1+(n-1)/64,64,0,stream>>>(g,ps,tasks,n,den,nao,omega,sr,lr,j,k);
  return cudaGetLastError();
}
}
