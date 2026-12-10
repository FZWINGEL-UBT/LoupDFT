#include "direct_gaussian.hpp"
#include "molecular_fit_integrals.hpp"
#include <cmath>

namespace ldft::molecular {
namespace {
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
// Gaussian derivatives are finite polynomials in the squared integration coordinate.
struct Moments { double c[14]; int degree; };
__device__ Moments polynomial(const Axis* a,double rho) {
  Moments product{};product.c[0]=1;
  for(int k=0;k<3;++k){
    Moments axis{};
    for(int n=0;n<=a[k].degree;++n){
      double factor=1;
      for(int j=0;j<=n/2;++j){
        double x=1;
        for(int t=0;t<n-2*j;++t)x*=a[k].delta;
        axis.c[n-j]+=a[k].e[n]*factor*x;
        factor*=double((n-2*j)*(n-2*j-1))/(2*(j+1));
      }
    }
    axis.degree=a[k].degree;
    Moments next{};next.degree=product.degree+axis.degree;
    for(int i=0;i<=product.degree;++i)for(int j=0;j<=axis.degree;++j)
      next.c[i+j]+=product.c[i]*axis.c[j];
    product=next;
  }
  double scale=1;
  for(int i=0;i<=product.degree;++i){product.c[i]*=scale;scale*=-2*rho;}
  return product;
}
__device__ void boys_values(int n,double x,double* F){
  if(x>n+1 || (n==0 && x>1e-10)){
    F[0]=.88622692545275801365*erf(sqrt(x))/sqrt(x);
    double ex=exp(-x);
    for(int i=1;i<=n;++i)F[i]=((2*i-1)*F[i-1]-ex)/(2*x);
  } else {
    // Positive series for the highest Boys order; downward recurrence is stable here.
    double term=1./(2*n+1),sum=term;
    for(int k=1;k<128;++k){
      term*=2*x/(2*n+2*k+1);sum+=term;
      if(term<2e-16*sum) break;
    }
    double ex=exp(-x); F[n]=ex*sum;
    for(int i=n;i>0;--i) F[i-1]=(2*x*F[i]+ex)/(2*i-1);
  }
 }
__device__ double apply_boys(const Moments& m,const double* F,double upper){
  const int n=m.degree;
  double u2=upper*upper,acc=m.c[n]*F[n];
  for(int i=n-1;i>=0;--i)acc=acc*u2+m.c[i]*F[i];
  return upper*acc;
}
__device__ double integrate(const Moments& m,double T,double upper){
  double F[14];boys_values(m.degree,T*upper*upper,F);
  return apply_boys(m,F,upper);
}
// Hermite coefficients for a single centered auxiliary primitive times the constant function.
__device__ PairAxis centered_hermite(int degree,double exponent){
  PairAxis a{};a.degree=degree;
  const double h=.5/exponent,h2=h*h;
  switch(degree){
    case 0:a.e[0]=1.;break;
    case 1:a.e[1]=h;break;
    case 2:a.e[0]=h;a.e[2]=h2;break;
    case 3:a.e[1]=3*h2;a.e[3]=h2*h;break;
    case 4:a.e[0]=3*h2;a.e[2]=6*h2*h;a.e[4]=h2*h2;break;
    default:return hermite(degree,0,0.,0.,exponent);
  }
  return a;
}
template<bool fitted=false>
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
  for (int l=0;l<(fitted?1:d.count);++l) {
    const auto A=ps[ia], B=ps[ib], C=ps[ic], D=fitted?Primitive{0.,1.}:ps[d.first+l];
    double p=A.exponent+B.exponent, q=C.exponent+D.exponent, rho=p*q/(p+q);
    Axis axes[3]{};
    double dist2=0, decay=0;
    for (int k=0;k<3;++k) {
      double ab=b.center[k]-a.center[k], cd=d.center[k]-c.center[k];
      double pa=B.exponent/p*ab, qc=D.exponent/q*cd;
      auto e=hermite(a.power[k],b.power[k],pa,pa-ab,p);
      auto f=fitted?centered_hermite(c.power[k],q):hermite(c.power[k],d.power[k],qc,qc-cd,q);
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
    auto poly=polynomial(axes,rho);
    if(!fitted || omega==0)full+=pref*integrate(poly,rho*dist2,1);
    if (omega>0) lr+=pref*integrate(poly,rho*dist2,omega/hypot(omega,sqrt(rho)));
  }
}

__device__ double overlap_axis(int la,int lb,double pa,double pb,double p) {
  // Gaussian product moments for a shifted monomial. Kinetic integrals raise lb by two.
  if (lb<0) return 0;
  double poly[10]{1};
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
      attr-=fac*2*3.14159265358979323846/p*atoms[c].charge*integrate(polynomial(axes,p),p*rr,1);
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
__global__ void diagonal_bounds(const Gaussian* basis,const Primitive* ps,int nao,double* bounds) {
  int a=blockIdx.y*blockDim.y+threadIdx.y,b=blockIdx.x*blockDim.x+threadIdx.x;
  if(a>=nao || b>a) return;
  double val=0,unused=0;
  integrals(basis,ps,{a,b,a,b},0.,val,unused);
  bounds[static_cast<long long>(a)*(a+1)/2+b]=sqrt(fabs(val));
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
namespace {
struct PrimaryProduct {
  PairAxis axes[3];
  double center[3],exponent,coefficient;
};
__device__ PrimaryProduct primary_product(const Gaussian& a,const Gaussian& b,Primitive A,Primitive B){
  PrimaryProduct prod;
  const double p=A.exponent+B.exponent;
  double decay=0.;
  for(int k=0;k<3;++k){
    const double ab=b.center[k]-a.center[k],pa=B.exponent/p*ab;
    prod.axes[k]=hermite(a.power[k],b.power[k],pa,pa-ab,p);
    prod.center[k]=a.center[k]+pa;
    decay+=A.exponent*B.exponent/p*ab*ab;
  }
  prod.exponent=p;
  prod.coefficient=34.986836655249725*std::exp(-decay)*A.coefficient*B.coefficient/p;
  return prod;
}
__device__ Moments single_axis_moments(const Axis& a){
  Moments m{};m.degree=a.degree;
  double powers[14];powers[0]=1.;
  for(int k=1;k<=a.degree;++k)powers[k]=powers[k-1]*a.delta;
  for(int n=0;n<=a.degree;++n){
    double factor=a.e[n];
    for(int j=0;j<=n/2;++j){
      m.c[n-j]+=factor*powers[n-2*j];
      factor*=double((n-2*j)*(n-2*j-1))/(2*(j+1));
    }
  }
  return m;
}
__device__ Moments fit_polynomial(const Axis* axes,double rho){
  // Most CHNO shell triples need only the first five Cartesian derivative polynomials.
  if(axes[0].degree>4 || axes[1].degree>4 || axes[2].degree>4)return polynomial(axes,rho);
  Moments result{};
  result.c[0]=1.;
  for(int k=0;k<3;++k){
    const auto& a=axes[k];
    double v[5]={a.e[0],0.,0.,0.,0.};
    const double x=a.delta,x2=x*x;
    switch(a.degree){
      case 4:v[4]=a.e[4]*x2*x2;v[3]=6*a.e[4]*x2;v[2]=3*a.e[4];[[fallthrough]];
      case 3:v[3]+=a.e[3]*x2*x;v[2]+=3*a.e[3]*x;[[fallthrough]];
      case 2:v[2]+=a.e[2]*x2;v[1]=a.e[2];[[fallthrough]];
      case 1:v[1]+=a.e[1]*x;
    }
    for(int i=result.degree+a.degree;i>=0;--i){
      double value=0.;
      for(int j=max(0,i-result.degree);j<=min(i,a.degree);++j)value+=result.c[i-j]*v[j];
      result.c[i]=value;
    }
    result.degree+=a.degree;
  }
  double scale=1.;
  for(int i=0;i<=result.degree;++i){result.c[i]*=scale;scale*=-2*rho;}
  return result;
}
__device__ double fit_auxiliary(const PrimaryProduct& ab,const Gaussian& c,Primitive C,double omega){
  Axis axes[3]{};
  const double p=ab.exponent,q=C.exponent,rho=p*q/(p+q);
  double dist2=0.;
  for(int k=0;k<3;++k){
    auto f=centered_hermite(c.power[k],q);
    auto& ax=axes[k];
    const auto& e=ab.axes[k];
    ax.degree=e.degree+f.degree;
    ax.delta=ab.center[k]-c.center[k];
    dist2+=ax.delta*ax.delta;
    // Only powers of the same parity as the auxiliary monomial have nonzero coefficients.
    for(int j=f.degree%2;j<=f.degree;j+=2)
      for(int i=0;i<=e.degree;++i)ax.e[i+j]+=e.e[i]*f.e[j]*(j%2?-1.:1.);
  }
  const double upper=omega>0?omega/hypot(omega,sqrt(rho)):1.;
  return ab.coefficient*C.coefficient/(q*sqrt(p+q))*integrate(fit_polynomial(axes,rho),rho*dist2,upper);
}
__global__ void three_center_kernel(const Gaussian* g,const Primitive* ps,const FitFunction* funcs,
                                    const FitTerm* terms,int naux,long long first,const int* pairs,
                                    double omega,double* out,const int* order){
  constexpr int chunk=8;
  __shared__ PrimaryProduct products[chunk];
  const int lane=blockIdx.x*blockDim.x+threadIdx.x,column=blockIdx.y;
  const int row=order && lane<naux?order[lane]:lane;
  const long long packed=pairs?pairs[column]:first+column;
  const int a=int((sqrt(8.*packed+1)-1)*.5),b=packed-static_cast<long long>(a)*(a+1)/2;
  const auto A=g[a],B=g[b];
  const int count=A.count*B.count;
  const auto f=row<naux?funcs[row]:FitFunction{0,0};
  double sum=0.;
  for(int offset=0;offset<count;offset+=chunk){
    const int width=min(chunk,count-offset),t=threadIdx.x;
    if(t<width){
      int i=offset+t;
      products[t]=primary_product(A,B,ps[A.first+i/B.count],ps[B.first+i%B.count]);
    }
    __syncthreads();
    for(int k=f.first;k<f.first+f.count;++k){
      const auto term=terms[k];const auto c=g[term.gaussian];
      double partial=0.;
      for(int j=0;j<width;++j)for(int ic=c.first;ic<c.first+c.count;++ic)
        partial+=fit_auxiliary(products[j],c,ps[ic],omega);
      sum+=term.coefficient*partial;
    }
    __syncthreads();
  }
  if(row<naux)out[static_cast<long long>(column)*naux+row]=sum;
}
__global__ void fit_kernel(const Gaussian* g,const Primitive* ps,int unit,const FitFunction* funcs,
                           const FitTerm* terms,int naux,bool metric,long long first,int count,
                           double omega,double* out,const int* pairs) {
  long long idx=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
  int rows=metric?1:naux;
  if(idx>=static_cast<long long>(count)*rows) return;
  long long pair=pairs?pairs[idx/rows]:first+idx/rows;
  int a=int((sqrt(8.*pair+1)-1)*.5);
  int b=int(pair-static_cast<long long>(a)*(a+1)/2);
  const FitFunction f=funcs[metric?a:idx%rows];
  double sum=0;
  for(int k=f.first;k<f.first+f.count;++k){
    FitTerm p=terms[k];
    if(metric){
      const FitFunction h=funcs[b];
      for(int l=h.first;l<h.first+h.count;++l){
        FitTerm q=terms[l]; double full=0,lr=0;
        integrals<true>(g,ps,{p.gaussian,unit,q.gaussian,unit},omega,full,lr);
        sum+=p.coefficient*q.coefficient*(omega>0?lr:full);
      }
    } else {
      double full=0,lr=0;
      integrals<true>(g,ps,{a,b,p.gaussian,unit},omega,full,lr);
      sum+=p.coefficient*(omega>0?lr:full);
    }
  }
  out[idx]=sum;
}
}
cudaError_t fit_three_center_ordered(cudaStream_t stream,const Gaussian* g,const Primitive* ps,
                          const FitFunction* funcs,const FitTerm* terms,int naux,long long first,
                          int count,double omega,double* out,const int* pairs,const int* order){
  if(count<1 || count>65535 || naux<1 || omega<0 || first<0)return cudaErrorInvalidValue;
  three_center_kernel<<<dim3((naux+63)/64,count),64,0,stream>>>(g,ps,funcs,terms,naux,first,pairs,omega,out,order);
  return cudaGetLastError();
}
cudaError_t fit_integrals(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
                          const FitFunction* funcs,const FitTerm* terms,int naux,bool metric,
                          long long first,int count,double omega,double* out,const int* pairs){
  if(count<1 || naux<1 || omega<0 || first<0) return cudaErrorInvalidValue;
  if(!metric && count<=65535){
    return fit_three_center_ordered(stream,g,ps,funcs,terms,naux,first,count,omega,out,pairs,nullptr);
  }
  long long total=static_cast<long long>(count)*(metric?1:naux);
  fit_kernel<<<(total+63)/64,64,0,stream>>>(g,ps,unit,funcs,terms,naux,metric,first,count,omega,out,pairs);
  return cudaGetLastError();
}
namespace {
__device__ PairAxis primary_derivative(const PairAxis& e,int la,int lb,double pa,double pb,
                                       double p,double exponent,bool first){
  const int l=first?la:lb;
  PairAxis down{};
  if(l)down=hermite(la-int(first),lb-int(!first),pa,pb,p);
  PairAxis result{};result.degree=e.degree+1;
  const double shift=first?pa:pb;
  for(int t=0;t<=result.degree;++t){
    double up=t<=e.degree?shift*e.e[t]:0.;
    if(t)up+=e.e[t-1]/(2*p);
    if(t<e.degree)up+=(t+1)*e.e[t+1];
    result.e[t]=2*exponent*up-(l && t<=down.degree?l*down.e[t]:0.);
  }
  return result;
}
// The primitive Gaussian products on both sides coincide, so the product
// centers have zero separation. Only even Hermite orders survive.
__device__ double self_norm(const PrimaryProduct& p,const PairAxis& dx,int axis){
 double c[15]{};c[0]=1.;int degree=0;
 for(int k=0;k<3;++k){
   const auto& v=k==axis?dx:p.axes[k];double m[8]{};
   double scale=1.;
   for(int l=0;l<=v.degree;++l){
     double coef=0.;
     for(int t=max(0,2*l-v.degree);t<=min(v.degree,2*l);++t)
       coef+=(t%2?-1.:1.)*v.e[t]*v.e[2*l-t];
     m[l]=scale*coef;
     scale*=-p.exponent*(2*l+1);
   }
   degree+=v.degree;
   for(int i=degree;i>=0;--i){
     double z=0.;
     for(int j=max(0,i-(degree-v.degree));j<=min(i,v.degree);++j)z+=m[j]*c[i-j];
     c[i]=z;
   }
 }
 double val=0.;for(int i=0;i<=degree;++i)val+=c[i]/(2*i+1);
 return fabs(p.coefficient)*sqrt(fabs(val)/(34.986836655249725*sqrt(2*p.exponent)));
}
__device__ double primitive_bound(const Gaussian* g,const Primitive* ps,int a,int b){
 const auto A=g[a],B=g[b];double sum[2][3]{};
 for(int i=A.first;i<A.first+A.count;++i)for(int j=B.first;j<B.first+B.count;++j){
   auto u=ps[i],v=ps[j];auto p=primary_product(A,B,u,v);
   for(int axis=0;axis<3;++axis){
     double ab=B.center[axis]-A.center[axis],pa=v.exponent/p.exponent*ab;
     for(int side=0;side<2;++side){
       auto d=primary_derivative(p.axes[axis],A.power[axis],B.power[axis],pa,pa-ab,p.exponent,
                                 side?v.exponent:u.exponent,side==0);
       sum[side][axis]+=self_norm(p,d,axis);
     }
   }
 }
 return max(sum[0][0],max(sum[0][1],sum[0][2]))+max(sum[1][0],max(sum[1][1],sum[1][2]));
}
__device__ void fit_primary_gradient(const Gaussian* g,const Primitive* ps,const FitTerm* terms,
  FitFunction f,int a,int b,int owner_a,int owner_b,int aux_owner,double omega,double weight,double* grad){
  if(owner_a==aux_owner && owner_b==aux_owner)return;
  const auto A=g[a],B=g[b];
  double sums[2][3]{};
  for(int ia=A.first;ia<A.first+A.count;++ia)for(int ib=B.first;ib<B.first+B.count;++ib){
    const auto u=ps[ia],v=ps[ib];
    auto product=primary_product(A,B,u,v);
    PairAxis differentiated[2][3];
    const int slots=owner_a==owner_b?1:2;
    for(int slot=0;slot<slots;++slot){
      if((slot?owner_b:owner_a)==aux_owner)continue;
      for(int axis=0;axis<3;++axis){
        const auto& base=product.axes[axis];
        if(owner_a==owner_b){
          PairAxis shifted{};shifted.degree=base.degree+1;
          for(int t=0;t<=base.degree;++t)shifted.e[t+1]=base.e[t];
          differentiated[slot][axis]=shifted;
        }else{
          double ab=B.center[axis]-A.center[axis],pa=v.exponent/product.exponent*ab;
          differentiated[slot][axis]=primary_derivative(base,A.power[axis],B.power[axis],pa,pa-ab,
                                product.exponent,slot?v.exponent:u.exponent,slot==0);
        }
      }
    }
    for(int t=f.first;t<f.first+f.count;++t){
      auto term=terms[t];const auto C=g[term.gaussian];
      for(int ic=C.first;ic<C.first+C.count;++ic){
        const auto cp=ps[ic];double p=product.exponent,q=cp.exponent,rho=p*q/(p+q);
        double upper=omega>0?omega/hypot(omega,sqrt(rho)):1.;
        double dist2=0.; int degree=1;
        Axis axes[3]{}; PairAxis aux[3];
        for(int axis=0;axis<3;++axis){
          aux[axis]=centered_hermite(C.power[axis],q);
          const auto& e=product.axes[axis];const auto& h=aux[axis];
          auto& ax=axes[axis];ax.degree=e.degree+h.degree;
          ax.delta=product.center[axis]-C.center[axis];dist2+=ax.delta*ax.delta;degree+=ax.degree;
          for(int j=h.degree%2;j<=h.degree;j+=2)for(int i=0;i<=e.degree;++i)
            ax.e[i+j]+=e.e[i]*h.e[j]*(j%2?-1.:1.);
        }
        double values[14];boys_values(degree,rho*dist2*upper*upper,values);
        double scale=term.coefficient*product.coefficient*cp.coefficient/(q*sqrt(p+q));
        Moments moment[3];
        for(int axis=0;axis<3;++axis)moment[axis]=single_axis_moments(axes[axis]);
        double factor=upper;
        for(int k=0;k<=degree;++k){values[k]*=factor;factor*=-2*rho*upper*upper;}
        for(int axis=0;axis<3;++axis){
          const auto base=axes[axis];const auto& h=aux[axis];
          const auto& left=moment[(axis+1)%3];const auto& right=moment[(axis+2)%3];
          double pair[14]{},adjoint[14]{};
          for(int a=0;a<=left.degree;++a)for(int b=0;b<=right.degree;++b)
            pair[a+b]+=left.c[a]*right.c[b];
          for(int k=0;k<=base.degree+1;++k)for(int j=0;j<=left.degree+right.degree;++j)
            adjoint[k]+=pair[j]*values[k+j];
          for(int slot=0;slot<slots;++slot){
            if((slot?owner_b:owner_a)==aux_owner)continue;
            const auto& e=differentiated[slot][axis];
            Axis ax{};ax.degree=e.degree+h.degree;ax.delta=base.delta;
            for(int j=h.degree%2;j<=h.degree;j+=2)for(int i=0;i<=e.degree;++i)
              ax.e[i+j]+=e.e[i]*h.e[j]*(j%2?-1.:1.);
            auto derivative=single_axis_moments(ax);
            double value=0.;
            for(int k=0;k<=derivative.degree;++k)value+=derivative.c[k]*adjoint[k];
            sums[slot][axis]+=scale*value;
          }
          axes[axis]=base;
        }
      }
    }
  }
  for(int axis=0;axis<3;++axis){
    if(owner_a!=aux_owner)atomicAdd(grad+3*owner_a+axis,weight*sums[0][axis]);
    if(owner_b!=owner_a && owner_b!=aux_owner)atomicAdd(grad+3*owner_b+axis,weight*sums[1][axis]);
    atomicAdd(grad+3*aux_owner+axis,-weight*(sums[0][axis]+sums[1][axis]));
  }
}
__global__ void charge_pair_bound_kernel(const Gaussian* g,const Primitive* ps,const int* ids,int count,
                                         int n,const double* density,double* pref){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  const int pair=ids[i],a=int((sqrt(8.*pair+1)-1)*.5),b=int(pair-static_cast<long long>(a)*(a+1)/2);
  pref[i]=primitive_bound(g,ps,a,b)*fabs(density[a+static_cast<long long>(b)*n])*(a==b?1:2);
}
__global__ void fit_grad_kernel(const Gaussian* g,const Primitive* ps,int unit,const FitFunction* funcs,
  const FitTerm* terms,const int* ao_atom,const int* aux_atom,int aux,const int* pairs,int count,int n,
  bool metric,double omega,const double* weights,double* grad,int first=0,int tile_rows=0,
  const double* charges=nullptr,const double* pref=nullptr,const double* local=nullptr,double cutoff=0.){
  const int task=blockIdx.x*blockDim.x+threadIdx.x;
  int i=task;
  if(tile_rows){
    if(task>=count*tile_rows)return;
    aux+=task/count;
    i=first+task%count;
    if(i>aux)return;
  }else if(i>=count)return;
  if(pref && pref[i]*local[aux+blockIdx.y]<=cutoff)return;
  int a=0,b=0;
  if(!metric){int pair=pairs[i]; a=int((sqrt(8.*pair+1)-1)*.5); b=pair-static_cast<long long>(a)*(a+1)/2;}
  double weight=metric?weights[task]*(i==aux?1:2):weights[a+static_cast<long long>(b)*n]*(a==b?1:2);
  if(charges){
    aux+=blockIdx.y;
    weight*=charges[aux];
  }
  if(weight==0) return;
  auto f=funcs[aux];
  if(!metric){
    fit_primary_gradient(g,ps,terms,f,a,b,ao_atom[a],ao_atom[b],aux_atom[aux],omega,weight,grad);
    return;
  }
  auto h=metric?funcs[i]:FitFunction{0,1};
  for(int slot=0;slot<(metric?1:2);++slot){
    int owner=metric?aux_atom[aux]:ao_atom[slot?b:a], opposite=metric?aux_atom[i]:aux_atom[aux];
    if(owner==opposite) continue;
    for(int axis=0;axis<3;++axis){
      double sum=0;
      for(int t=f.first;t<f.first+f.count;++t)for(int u=h.first;u<h.first+h.count;++u){
        auto p=terms[t];
        Quartet q=metric?Quartet{p.gaussian,unit,terms[u].gaussian,unit}:Quartet{a,b,p.gaussian,unit};
        double full=0,lr=0;
        integrals<true>(g,ps,q,omega,full,lr,slot,axis,1);
        integrals<true>(g,ps,q,omega,full,lr,slot,axis,-1);
        sum+=p.coefficient*(metric?terms[u].coefficient:1.)*(omega>0?lr:full);
      }
      atomicAdd(grad+3*owner+axis,weight*sum);
      atomicAdd(grad+3*opposite+axis,-weight*sum);
    }
  }
}
}
cudaError_t fit_derivative(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
                           const FitFunction* funcs,const FitTerm* terms,const int* ao_atom,const int* aux_atom,
                           int aux,const int* pairs,int count,int n,bool metric,double omega,
                           const double* weights,double* grad){
  if(count<=0) return cudaErrorInvalidValue;
  fit_grad_kernel<<<(count+63)/64,64,0,stream>>>(g,ps,unit,funcs,terms,ao_atom,aux_atom,
    aux,pairs,count,n,metric,omega,weights,grad);
  return cudaGetLastError();
}
cudaError_t fit_charge_pair_bounds(cudaStream_t stream,const Gaussian* g,const Primitive* ps,
  const int* ids,int count,int n,const double* density,double* pref){
  if(count<=0)return cudaErrorInvalidValue;
  charge_pair_bound_kernel<<<(count+63)/64,64,0,stream>>>(g,ps,ids,count,n,density,pref);
  return cudaGetLastError();
}
cudaError_t fit_charge_derivative(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
  const FitFunction* funcs,const FitTerm* terms,const int* ao_atom,const int* owner,
  int aux,const int* pairs,int count,int n,const double* density,const double* charges,double* grad){
  return fit_charge_derivative_budgeted(stream,g,ps,unit,funcs,terms,ao_atom,owner,aux,pairs,count,n,
                                        density,charges,grad,nullptr,nullptr,0.);
}
cudaError_t fit_charge_derivative_budgeted(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
  const FitFunction* funcs,const FitTerm* terms,const int* ao_atom,const int* owner,
  int aux,const int* pairs,int count,int n,const double* density,const double* charges,double* grad,
  const double* pref,const double* local,double cutoff){
  if(aux<=0 || count<=0)return cudaErrorInvalidValue;
  constexpr int rows_per_launch=8;
  for(int row=0;row<aux;row+=rows_per_launch){
    dim3 blocks((count+63)/64,std::min(rows_per_launch,aux-row));
    fit_grad_kernel<<<blocks,64,0,stream>>>(g,ps,unit,funcs,terms,ao_atom,owner,
      row,pairs,count,n,false,0.,density,grad,0,0,charges,pref,local,cutoff);
    auto status=cudaGetLastError();
    if(status!=cudaSuccess)return status;
  }
  return cudaSuccess;
}
cudaError_t fit_metric_derivative_tile(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
  const FitFunction* funcs,const FitTerm* terms,const int* owner,int row,int rows,int col,int cols,
  double omega,const double* weights,double* grad){
  if(rows<=0 || cols<=0)return cudaErrorInvalidValue;
  fit_grad_kernel<<<(rows*cols+63)/64,64,0,stream>>>(g,ps,unit,funcs,terms,nullptr,owner,
    row,nullptr,cols,0,true,omega,weights,grad,col,rows);
  return cudaGetLastError();
}
namespace {
// A center derivative raises or lowers one Cartesian power. The nuclear attraction
// center derivative follows from translating the two orbitals and the nucleus together.
__global__ void core_gradient(const Gaussian* gs,int n,const Primitive* ps,const Nucleus* atoms,
                              int nat,const int* owner,const double* den,const double* weighted,double* grad){
  int pair=blockIdx.x*blockDim.x+threadIdx.x;
  if(pair>=static_cast<long long>(n)*(n+1)/2) return;
  int a=int((sqrt(8.*pair+1)-1)*.5),b=pair-static_cast<long long>(a)*(a+1)/2;
  int axis=blockIdx.y,slot=blockIdx.z;
  int oa=owner[slot?b:a];double mult=a==b?1.:2.;
  double d=mult*den[a+static_cast<long long>(b)*n],w=mult*weighted[a+static_cast<long long>(b)*n];
  double local=0;
  for(int ia=gs[a].first;ia<gs[a].first+gs[a].count;++ia)
  for(int ib=gs[b].first;ib<gs[b].first+gs[b].count;++ib){
    auto A=ps[ia],B=ps[ib];double p=A.exponent+B.exponent;
    for(int sh=-1;sh<=1;sh+=2){
      auto ga=gs[a],gb=gs[b];int degree=slot?gb.power[axis]:ga.power[axis];
      if(sh<0 && degree==0)continue;
      if(slot)gb.power[axis]+=sh;else ga.power[axis]+=sh;
      double z[3],lap[3],center[3],decay=0;
      Axis axes[3]{};
      for(int k=0;k<3;++k){
        double ab=gb.center[k]-ga.center[k],pa=B.exponent/p*ab,pb=pa-ab;
        int la=ga.power[k],lb=gb.power[k];
        center[k]=ga.center[k]+pa;decay+=A.exponent*B.exponent/p*ab*ab;
        auto h=hermite(la,lb,pa,pb,p); axes[k].degree=h.degree;
        for(int u=0;u<=h.degree;++u)axes[k].e[u]=h.e[u];
        z[k]=h.e[0];
        lap[k]=lb*(lb-1)*overlap_axis(la,lb-2,pa,pb,p)
              -2*B.exponent*(2*lb+1)*z[k]+4*B.exponent*B.exponent*overlap_axis(la,lb+2,pa,pb,p);
      }
      double fac=A.coefficient*B.coefficient*exp(-decay)*(sh<0?-degree:2*(slot?B.exponent:A.exponent));
      double vol=fac*pow(3.14159265358979323846/p,1.5);
      double term=vol*(-.5*d*(lap[0]*z[1]*z[2]+z[0]*lap[1]*z[2]+z[0]*z[1]*lap[2])-w*z[0]*z[1]*z[2]);
      local+=term;
      for(int c=0;c<nat;++c)if(c!=oa){
        double rr=0;
        for(int k=0;k<3;++k){axes[k].delta=center[k]-atoms[c].center[k];rr+=axes[k].delta*axes[k].delta;}
        double v=-d*fac*(6.2831853071795864769/p)*atoms[c].charge*integrate(polynomial(axes,p),p*rr,1);
        local+=v;atomicAdd(grad+3*c+axis,-v);
      }
    }
  }
  atomicAdd(grad+3*oa+axis,local);
}
}
cudaError_t one_electron_gradient(cudaStream_t stream,const Gaussian* g,int n,const Primitive* p,
                                  const Nucleus* atoms,int nat,const int* owner,const double* density,
                                  const double* weighted,double* grad){
  long long pairs=static_cast<long long>(n)*(n+1)/2;
  if(n<1 || pairs>INT32_MAX) return cudaErrorInvalidValue;
  core_gradient<<<dim3((pairs+63)/64,3,2),64,0,stream>>>(g,n,p,atoms,nat,owner,density,weighted,grad);
  return cudaGetLastError();
}
cudaError_t schwarz_bounds(cudaStream_t stream,const Gaussian* basis,const Primitive* primitives,int nao,double* bounds) {
  if(nao<=0) return cudaErrorInvalidValue;
  diagonal_bounds<<<dim3((nao+15)/16,(nao+7)/8),dim3(16,8),0,stream>>>(basis,primitives,nao,bounds);
  return cudaGetLastError();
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

#include "numerics/molecular_fourier.hpp"
namespace ldft::molecular {
namespace {
struct ComplexPair { double r,i; };
__device__ ComplexPair multiply(ComplexPair a,ComplexPair b){
  return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};
}
__device__ ComplexPair fourier_axis(int la,int lb,double pa,double pb,double p,double k){
  auto e=hermite(la,lb,pa,pb,p);
  ComplexPair v={e.e[e.degree],0.};
  for(int l=e.degree-1;l>=0;--l)v={e.e[l]+k*v.i,-k*v.r};
  return v;
}
template<bool derivative=false>
__global__ void fourier_matrix(const Gaussian* basis,const Primitive* ps,int n,FourierMode mode,double* matrices,
                               const int* owner=nullptr,double* gradient=nullptr){
  int idx=blockIdx.x*blockDim.x+threadIdx.x;
  if(idx>=static_cast<long long>(n)*(n+1)/2)return;
  int a=int((sqrt(8.*idx+1)-1)*.5),b=idx-a*(a+1)/2;
  const auto A=basis[a],B=basis[b];
  double real=0.,imag=0.;
  ComplexPair dA[3]{};
  double k2=mode.k[0]*mode.k[0]+mode.k[1]*mode.k[1]+mode.k[2]*mode.k[2];
  for(int ia=A.first;ia<A.first+A.count;++ia)for(int ib=B.first;ib<B.first+B.count;++ib){
    auto u=ps[ia],v=ps[ib];double p=u.exponent+v.exponent,ab2=0.,phase=0.;
    ComplexPair polynomial={1.,0.},axes[3],raised[3];
    for(int j=0;j<3;++j){
      double ab=B.center[j]-A.center[j],pa=v.exponent/p*ab;
      ab2+=ab*ab;phase-=mode.k[j]*(A.center[j]+pa);
      axes[j]=fourier_axis(A.power[j],B.power[j],pa,pa-ab,p,mode.k[j]);
      polynomial=multiply(polynomial,axes[j]);
      if constexpr(derivative){
        if(owner[a]!=owner[b]){
          auto up=fourier_axis(A.power[j]+1,B.power[j],pa,pa-ab,p,mode.k[j]);
          ComplexPair down{};
          if(A.power[j])down=fourier_axis(A.power[j]-1,B.power[j],pa,pa-ab,p,mode.k[j]);
          raised[j]={2*u.exponent*up.r-A.power[j]*down.r,2*u.exponent*up.i-A.power[j]*down.i};
        }
      }
    }
    double sine,cosine;sincos(phase,&sine,&cosine);
    auto combined=multiply(polynomial,{cosine,sine});
    double vol=3.14159265358979323846/p;
    double scale=u.coefficient*v.coefficient*vol*sqrt(vol)*exp(-(u.exponent*v.exponent*ab2+.25*k2)/p);
    real+=scale*combined.r;imag+=scale*combined.i;
    if constexpr(derivative){
      if(owner[a]!=owner[b])for(int j=0;j<3;++j){
        auto x=multiply(multiply(raised[j],axes[(j+1)%3]),axes[(j+2)%3]);
        x=multiply(x,{cosine,sine});dA[j].r+=scale*x.r;dA[j].i+=scale*x.i;
      }
    }
  }
  long long nn=static_cast<long long>(n)*n,ab=a+static_cast<long long>(b)*n,ba=b+static_cast<long long>(a)*n;
  if constexpr(!derivative){
    matrices[ab]=matrices[ba]=real;matrices[nn+ab]=matrices[nn+ba]=imag;
  }else{
    const double wr=matrices[ab],wi=matrices[nn+ab],scale=-2*mode.weight*(a==b?1.:2.);
    for(int j=0;j<3;++j){
      double total=mode.k[j]*(wr*imag-wi*real);
      double part=wr*dA[j].r+wi*dA[j].i;
      if(owner[a]!=owner[b])atomicAdd(gradient+3*owner[a]+j,scale*part);
      atomicAdd(gradient+3*owner[b]+j,scale*(total-part));
    }
  }
}
}
cudaError_t fourier_pair_matrix(cudaStream_t s,const Gaussian* g,const Primitive* p,int n,
                                FourierMode mode,double* b,const int* owners,double* grad){
  const int blocks=static_cast<int>((static_cast<long long>(n)*(n+1)/2+127)/128);
  if(grad)fourier_matrix<true><<<blocks,128,0,s>>>(g,p,n,mode,b,owners,grad);
  else fourier_matrix<<<blocks,128,0,s>>>(g,p,n,mode,b);
  return cudaGetLastError();
}
}
