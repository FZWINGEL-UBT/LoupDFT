#include "molecular_fit.hpp"
#include "crystal/molecular_fit_basis.hpp"
#include "core/parallel_for.cuh"
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <unistd.h>
#include <fcntl.h>

namespace ldft::molecular {
namespace {
constexpr int pair_tile=1024;
constexpr double metric_tol=1e-10;
constexpr double omega[2]={0.,.3}, exchange[2]={.15,.85};
template<class T> T* upload(Device& dev,const std::vector<T>& data){
  T* p=dev.arena().alloc<T>(data.size());dev.upload(p,data.data(),data.size()*sizeof(T));return p;
}
struct DeviceBasis {
  const Gaussian* g; const Primitive* ps; const FitFunction* f; const FitTerm* t;
  DeviceBasis(Device& d,const FitBasis& h):g(upload(d,h.gaussian)),ps(upload(d,h.primitives)),
      f(upload(d,h.functions)),t(upload(d,h.terms)){}
};
void product(Device& d,bool trans_a,bool trans_b,int m,int n,int k,double alpha,
             const double* a,int lda,const double* b,int ldb,double beta,double* c,int ldc){
  const bool emulated=d.begin_gemm(double(m)*n*k);
  LDFT_LIB("RI gemm",cublasDgemm(d.blas(),trans_a?CUBLAS_OP_T:CUBLAS_OP_N,
           trans_b?CUBLAS_OP_T:CUBLAS_OP_N,m,n,k,&alpha,a,lda,b,ldb,&beta,c,ldc));
  if(emulated)d.end_gemm();
}
void row_io(FILE* f,i64 offset,double* buf,size_t count,bool write){
  const int fd=fileno(f);
  char* p=reinterpret_cast<char*>(buf);
  size_t left=count*sizeof(double);
  off_t pos=off_t(offset)*sizeof(double);
  while(left){
    ssize_t got=write?pwrite(fd,p,left,pos):pread(fd,p,left,pos);
    if(got<0 && errno==EINTR) continue;
    LDFT_REQUIRE(got>0,"fitted-integral scratch I/O failed: "<<(got<0?std::strerror(errno):"unexpected EOF"));
    left-=got;pos+=got;p+=got;
  }
}
void unpack(Device& dev,const int* pair,int count,int n,const double* packed,double* matrix){
  parallel_for(dev,count,[=] __device__(i64 i){
    int p=pair[i],a=int((sqrt(8.*p+1)-1)*.5),b=p-i64(a)*(a+1)/2;
    matrix[a+i64(b)*n]=matrix[b+i64(a)*n]=packed[i];
  });
}
}

void configure_molecular_blas(Device& dev){
  const char* mode=std::getenv("LOUPDFT_MOLECULAR_GEMM");
  if(!mode || std::strcmp(mode,"native")==0)return;
  LDFT_REQUIRE(std::strcmp(mode,"emulated")==0,"LOUPDFT_MOLECULAR_GEMM must be native or emulated");
  // On the A4000 the 1764-by-1764, 102-occupied test did not benefit; both
  // larger cases did. Ordinary FP64 remains active outside selected products.
  dev.set_gemm_emulation(3,0);
  dev.set_gemm_emulation_work(1e9);
}

MolecularFit::Channel MolecularFit::factor(const GaussianMolecule& mol,double w,bool inverse){
  ArenaScope scope(dev.arena()); auto& ar=dev.arena();
  FitBasis host(mol); DeviceBasis bas(dev,host);
  const int na=aux;
  i64 tri=i64(na)*(na+1)/2;
  LDFT_REQUIRE(tri<=INT32_MAX,"auxiliary metric index overflow");
  auto* metric=ar.alloc<double>(i64(na)*na);
  {
    ArenaScope temp(ar);
    auto* packed=ar.alloc<double>(tri);
    LDFT_CUDA(fit_integrals(dev.stream(),bas.g,bas.ps,host.constant,bas.f,bas.t,na,true,0,int(tri),w,packed));
    parallel_for(dev,tri,[=] __device__(i64 p){
      int a=int((sqrt(8.*p+1)-1)*.5),b=p-i64(a)*(a+1)/2;
      metric[a+i64(b)*na]=metric[b+i64(a)*na]=packed[p];
    });
  }
  auto* eigen=ar.alloc<double>(na);
  {
    ArenaScope temp(ar); int work_size;
    LDFT_LIB("RI metric workspace",cusolverDnDsyevd_bufferSize(dev.solver(),CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,na,metric,na,eigen,&work_size));
    auto* work=ar.alloc<double>(work_size);auto* info=ar.alloc<int>(1);
    LDFT_LIB("RI metric diagonalization",cusolverDnDsyevd(dev.solver(),CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,na,metric,na,eigen,work,work_size,info));
    int status;dev.download(&status,info,sizeof(status));LDFT_REQUIRE(status==0,"RI metric eigensolve failed "<<status);
  }
  std::vector<double> ev(na);dev.download(ev.data(),eigen,na*sizeof(double));
  LDFT_REQUIRE(std::isfinite(ev.back()) && ev.front()>-1e-7,"indefinite RI metric "<<ev.front());
  int skip=std::upper_bound(ev.begin(),ev.end(),metric_tol)-ev.begin(),rank=na-skip;
  LDFT_REQUIRE(rank>0,"empty RI metric");
  int rows=inverse?na:rank;
  const bool trace=std::getenv("LOUPDFT_FIT_TIMING")!=nullptr;
  if(trace)std::fprintf(stderr,"RI omega %.1f inverse %d rank %d pairs %zu scratch %.3f GiB\n",
                       w,inverse,rank,pairs.size(),double(rows)*pairs.size()*8/(1ULL<<30));
  Channel result{File(std::tmpfile()),rows};
  LDFT_REQUIRE(result.factors,"could not create a private RI scratch file");
  // Reserve real space before the first expensive integral pass; fail without filling the filesystem.
  int status=posix_fallocate(fileno(result.factors.get()),0,off_t(rows)*pairs.size()*sizeof(double));
  LDFT_REQUIRE(status==0,"RI scratch reservation failed: "<<std::strerror(status));
  int tile=std::min<int>(pairs.size(),pair_tile);
  auto* indices=ar.alloc<int>(tile);
  auto *raw=ar.alloc<double>(i64(na)*tile), *rot=ar.alloc<double>(i64(rank)*tile);
  auto *output=ar.alloc<double>(i64(rows)*tile);
  std::vector<double> buf(size_t(rows)*tile);
  auto started=std::chrono::steady_clock::now();
  for(int first=0;first<int(pairs.size());first+=tile){
    int count=std::min<int>(tile,pairs.size()-first);
    dev.upload(indices,pairs.data()+first,count*sizeof(int));
    LDFT_CUDA(fit_integrals(dev.stream(),bas.g,bas.ps,host.constant,bas.f,bas.t,na,false,0,count,w,raw,indices));
    product(dev,true,false,rank,count,na,1.,metric+i64(skip)*na,na,raw,na,0.,rot,rank);
    parallel_for(dev,i64(rank)*count,[=] __device__(i64 i){
      double v=eigen[skip+i%rank];rot[i]/=inverse?v:sqrt(v);
    });
    if(inverse) product(dev,true,true,count,na,rank,1.,rot,rank,metric+i64(skip)*na,na,0.,output,count);
    else parallel_for(dev,i64(rank)*count,[=] __device__(i64 i){output[(i%rank)*count+i/rank]=rot[i];});
    dev.download(buf.data(),output,size_t(rows)*count*sizeof(double));
    for(int row=0;row<rows;++row)
      row_io(result.factors.get(),i64(row)*pairs.size()+first,buf.data()+size_t(row)*count,count,true);
    if(trace && (first==0 || (first/tile)%256==0))
      std::fprintf(stderr,"RI pairs %d/%zu wall %.3f s\n",first+count,pairs.size(),
                   std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count());
  }
  return result;
}

MolecularFit::MolecularFit(Device& d,const GaussianMolecule& mol,double tol):
    dev(d),n(mol.orbitals.size()),occ(mol.nocc),aux(FitBasis(mol).functions.size()){
  LDFT_REQUIRE(tol>=0 && std::isfinite(tol),"invalid RI pair cutoff");
  {
    ArenaScope temp(dev.arena());i64 tri=i64(n)*(n+1)/2;
    LDFT_REQUIRE(tri<=INT32_MAX,"RI AO-pair index overflow");
    auto* bounds=dev.arena().alloc<double>(tri);
    LDFT_CUDA(schwarz_bounds(dev.stream(),upload(dev,mol.orbitals),upload(dev,mol.primitives),n,bounds));
    std::vector<double> buf(tri);dev.download(buf.data(),bounds,tri*sizeof(double));
    for(int i=0;i<tri;++i) if(buf[i]>tol) pairs.push_back(i);
  }
  LDFT_REQUIRE(!pairs.empty(),"empty RI AO-pair list");
  for(int channel=0;channel<2;++channel) channels[channel]=factor(mol,omega[channel],false);
}

void MolecularFit::build(const double* density,const double* occupied,double* j,double* k){
  ArenaScope scope(dev.arena());auto& ar=dev.arena();int count=pairs.size();
  auto* ids=upload(dev,pairs);auto* packed=ar.alloc<double>(count);
  i64 nn=i64(n)*n;
  auto* b=ar.alloc_zero<double>(nn);auto* bc=ar.alloc<double>(i64(n)*occ);
  std::vector<double> buf(count);
  dev.zero(j,nn*sizeof(double));dev.zero(k,nn*sizeof(double));
  for(int ch=0;ch<2;++ch) for(int row=0;row<channels[ch].rows;++row){
    row_io(channels[ch].factors.get(),i64(row)*count,buf.data(),count,false);
    dev.upload(packed,buf.data(),count*sizeof(double)); unpack(dev,ids,count,n,packed,b);
    if(ch==0){
      double contraction=reduce_sum<1>(dev,nn,[=] __device__(i64 i,double* acc){acc[0]+=density[i]*b[i];})[0];
      parallel_for(dev,nn,[=] __device__(i64 i){j[i]+=contraction*b[i];});
    }
    product(dev,false,false,n,occ,n,1.,b,n,occupied,n,0.,bc,n);
    product(dev,false,true,n,n,occ,2*exchange[ch],bc,n,bc,n,1.,k,n);
  }
}

void MolecularFit::gradient(const GaussianMolecule& mol,const double* density,const double* occupied,double* grad){
  // At stationarity q=M^+ A.  Differentiate A^T M^+ A through 2 q dA - q^T dM q.
  // For exchange the occupied representation stores H_P = C^T q_P C.
  for(auto& c:channels)c.factors.reset();
  for(int ch=0;ch<2;++ch){
    auto coeff=factor(mol,omega[ch],true);
    ArenaScope scope(dev.arena());auto& ar=dev.arena();
    FitBasis host(mol);DeviceBasis bas(dev,host);
    auto* ao_atom=upload(dev,mol.ao_to_atom);auto* aux_atom=upload(dev,host.owner);auto* ids=upload(dev,pairs);
    int count=pairs.size(),no=occ,na=aux; i64 nn=i64(n)*n,oo=i64(no)*no;
    auto* packed=ar.alloc<double>(count);auto* q=ar.alloc_zero<double>(nn);
    auto* tmp=ar.alloc<double>(i64(n)*no);auto* h=ar.alloc<double>(oo);auto* weight=ar.alloc<double>(nn);
    std::vector<double> buf(count),hbuf(oo),rho(na);
    File hs(std::tmpfile());LDFT_REQUIRE(hs,"unable to open RI metric gradient scratch");
    for(int a=0;a<na;++a){
      row_io(coeff.factors.get(),i64(a)*count,buf.data(),count,false);
      dev.upload(packed,buf.data(),count*sizeof(double));unpack(dev,ids,count,n,packed,q);
      product(dev,false,false,n,no,n,1.,q,n,occupied,n,0.,tmp,n);
      product(dev,true,false,no,no,n,1.,occupied,n,tmp,n,0.,h,no);
      dev.download(hbuf.data(),h,oo*sizeof(double));row_io(hs.get(),i64(a)*oo,hbuf.data(),oo,true);
      for(int i=0;i<no;++i)rho[a]+=2*hbuf[i+i64(i)*no];
      product(dev,false,false,n,no,no,1.,occupied,n,h,no,0.,tmp,n);
      product(dev,false,true,n,n,no,-2*exchange[ch],tmp,n,occupied,n,0.,weight,n);
      double charge=ch==0?rho[a]:0.;
      parallel_for(dev,nn,[=] __device__(i64 i){weight[i]+=charge*density[i];});
      LDFT_CUDA(fit_derivative(dev.stream(),bas.g,bas.ps,host.constant,bas.f,bas.t,ao_atom,aux_atom,a,ids,count,n,false,omega[ch],weight,grad));
    }
    constexpr int block=32;
    auto *left=ar.alloc<double>(block*oo),*right=ar.alloc<double>(block*oo);
    auto *dots=ar.alloc<double>(block*block),*charges=upload(dev,rho),*mw=ar.alloc<double>(na);
    std::vector<double> hb(block*oo);
    for(int a=0;a<na;a+=block){
      int m=std::min(block,na-a);row_io(hs.get(),i64(a)*oo,hb.data(),m*oo,false);
      dev.upload(left,hb.data(),m*oo*sizeof(double));
      for(int b=0;b<=a;b+=block){
        int l=std::min(block,na-b);
        row_io(hs.get(),i64(b)*oo,hb.data(),l*oo,false);dev.upload(right,hb.data(),l*oo*sizeof(double));
        product(dev,true,false,l,m,oo,exchange[ch],right,oo,left,oo,0.,dots,l);
        if(ch==0)parallel_for(dev,l*m,[=] __device__(i64 i){dots[i]-=.5*charges[b+i%l]*charges[a+i/l];});
        for(int i=0;i<m;++i){
          // Kernel consumes the absolute auxiliary column index.
          int upto=std::min(b+l,a+i+1);
          if(upto>b){
            dev.copy(mw+b,dots+i*l,(upto-b)*sizeof(double));
            // Only process the freshly copied interval.
            LDFT_CUDA(fit_metric_derivative(dev.stream(),bas.g,bas.ps,host.constant,bas.f,bas.t,
                     aux_atom,a+i,b,upto-b,omega[ch],mw,grad));
          }
        }
      }
    }
  }
}
}

