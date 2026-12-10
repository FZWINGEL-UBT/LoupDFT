#include "molecular_fit.hpp"
#include "molecular_charge_screen.hpp"
#include "molecular_scratch.hpp"
#include "numerics/molecular_fourier.hpp"
#include "crystal/molecular_fit_basis.hpp"
#include "core/parallel_for.cuh"
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <span>
#include <future>
#include <omp.h>
#include <sys/mman.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <unistd.h>
#include <fcntl.h>

namespace ldft::molecular {
namespace {
MolecularFit::File scratch_file(const char* directory=nullptr){
  if(!directory || !*directory)directory=std::getenv("LOUPDFT_MOLECULAR_SCRATCH");
  if(!directory || !*directory)return MolecularFit::File(std::tmpfile());
  std::string path=std::string(directory)+"/loupdft-XXXXXX";
  const int fd=mkstemp(path.data());
  LDFT_REQUIRE(fd>=0,"could not create RI scratch in "<<directory<<": "<<std::strerror(errno));
  if(unlink(path.c_str())!=0){
    int error=errno;close(fd);
    LDFT_REQUIRE(false,"could not unlink private RI scratch: "<<std::strerror(error));
  }
  FILE* file=fdopen(fd,"w+b");
  if(!file)close(fd);
  return MolecularFit::File(file);
}
// Positive radial nodes for omega=0.3 (16-point Gauss-Hermite) and one hemisphere of Lebedev-50.
constexpr double radii[]={0.16408862768289145, 0.4937708694867935, 0.82815512351932852, 1.1710727945497523, 1.5277212947084888, 1.9061994971879734, 2.3216687429160738, 2.8132433635834913};
constexpr double radial_weights[]={0.19401476958620448, 0.10719943269838519, 0.032013077686523957, 0.0049199165986559398, 0.0003561062600113573, 1.0358542528825194e-05, 8.8654937827656134e-08, 1.0140617578708455e-10};
constexpr FourierMode angular_modes[]={
  {{1, 0, 0}, 0.025396825396825397},
  {{0, 1, 0}, 0.025396825396825397},
  {{0, 0, 1}, 0.025396825396825397},
  {{0, 0.70710678118654757, 0.70710678118654757}, 0.045149911816578472},
  {{0, 0.70710678118654757, -0.70710678118654757}, 0.045149911816578472},
  {{0.70710678118654757, 0, 0.70710678118654757}, 0.045149911816578472},
  {{0.70710678118654757, 0, -0.70710678118654757}, 0.045149911816578472},
  {{0.70710678118654757, 0.70710678118654757, 0}, 0.045149911816578472},
  {{0.70710678118654757, -0.70710678118654757, 0}, 0.045149911816578472},
  {{0.57735026918962573, 0.57735026918962573, 0.57735026918962573}, 0.042187500000000003},
  {{0.57735026918962573, -0.57735026918962573, 0.57735026918962573}, 0.042187500000000003},
  {{0.57735026918962573, 0.57735026918962573, -0.57735026918962573}, 0.042187500000000003},
  {{0.57735026918962573, -0.57735026918962573, -0.57735026918962573}, 0.042187500000000003},
  {{0.30151134457776357, 0.30151134457776357, 0.90453403373329089}, 0.040346671075837733},
  {{0.30151134457776357, -0.30151134457776357, 0.90453403373329089}, 0.040346671075837733},
  {{0.30151134457776357, 0.30151134457776357, -0.90453403373329089}, 0.040346671075837733},
  {{0.30151134457776357, -0.30151134457776357, -0.90453403373329089}, 0.040346671075837733},
  {{0.30151134457776357, 0.90453403373329089, 0.30151134457776357}, 0.040346671075837733},
  {{0.30151134457776357, -0.90453403373329089, 0.30151134457776357}, 0.040346671075837733},
  {{0.30151134457776357, 0.90453403373329089, -0.30151134457776357}, 0.040346671075837733},
  {{0.30151134457776357, -0.90453403373329089, -0.30151134457776357}, 0.040346671075837733},
  {{0.90453403373329089, 0.30151134457776357, 0.30151134457776357}, 0.040346671075837733},
  {{0.90453403373329089, -0.30151134457776357, 0.30151134457776357}, 0.040346671075837733},
  {{0.90453403373329089, 0.30151134457776357, -0.30151134457776357}, 0.040346671075837733},
  {{0.90453403373329089, -0.30151134457776357, -0.30151134457776357}, 0.040346671075837733},
};
// Positive 12-point Gauss-Hermite nodes and Lebedev-26 hemisphere for early SCF.
constexpr double coarse_radii[]={0.18854422575261548, 0.56867303474409825, 0.9586095810915628, 1.3677042483006359, 1.8123822150725337, 2.3338349387218691};
constexpr double coarse_weights[]={0.21777561859689418, 0.099500733158325361, 0.019712798433080086, 0.0014917493189958288, 3.2749072164238738e-05, 1.0154919408734165e-07};
constexpr FourierMode coarse_angles[]={
  {{1, 0, 0}, 0.095238095238095233},
  {{0, 1, 0}, 0.095238095238095233},
  {{0, 0, 1}, 0.095238095238095233},
  {{0, 0.70710678118654757, 0.70710678118654757}, 0.076190476190476183},
  {{0, 0.70710678118654757, -0.70710678118654757}, 0.076190476190476183},
  {{0.70710678118654757, 0, 0.70710678118654757}, 0.076190476190476183},
  {{0.70710678118654757, 0, -0.70710678118654757}, 0.076190476190476183},
  {{0.70710678118654757, 0.70710678118654757, 0}, 0.076190476190476183},
  {{0.70710678118654757, -0.70710678118654757, 0}, 0.076190476190476183},
  {{0.57735026918962573, 0.57735026918962573, 0.57735026918962573}, 0.064285714285714265},
  {{0.57735026918962573, -0.57735026918962573, 0.57735026918962573}, 0.064285714285714265},
  {{0.57735026918962573, 0.57735026918962573, -0.57735026918962573}, 0.064285714285714265},
  {{0.57735026918962573, -0.57735026918962573, -0.57735026918962573}, 0.064285714285714265},
};
// Hemisphere rules for radius-dependent Lebedev quadrature.
constexpr FourierMode angles6[]={
  {{1, 0, 0}, 0.33333333333333331},
  {{0, 1, 0}, 0.33333333333333331},
  {{0, 0, 1}, 0.33333333333333331},
};
constexpr FourierMode angles14[]={
  {{1, 0, 0}, 0.13333333333333336},
  {{0, 1, 0}, 0.13333333333333336},
  {{0, 0, 1}, 0.13333333333333336},
  {{0.57735026918962573, 0.57735026918962573, 0.57735026918962573}, 0.15000000000000002},
  {{0.57735026918962573, -0.57735026918962573, 0.57735026918962573}, 0.15000000000000002},
  {{0.57735026918962573, 0.57735026918962573, -0.57735026918962573}, 0.15000000000000002},
  {{0.57735026918962573, -0.57735026918962573, -0.57735026918962573}, 0.15000000000000002},
};
constexpr FourierMode angles38[]={
  {{1, 0, 0}, 0.019047619047619049},
  {{0, 1, 0}, 0.019047619047619049},
  {{0, 0, 1}, 0.019047619047619049},
  {{0.57735026918962573, 0.57735026918962573, 0.57735026918962573}, 0.064285714285714279},
  {{0.57735026918962573, -0.57735026918962573, 0.57735026918962573}, 0.064285714285714279},
  {{0.57735026918962573, 0.57735026918962573, -0.57735026918962573}, 0.064285714285714279},
  {{0.57735026918962573, -0.57735026918962573, -0.57735026918962573}, 0.064285714285714279},
  {{0.4597008433809831, 0.88807383397711526, 0}, 0.057142857142857141},
  {{0.4597008433809831, -0.88807383397711526, 0}, 0.057142857142857141},
  {{0.88807383397711526, 0.4597008433809831, 0}, 0.057142857142857141},
  {{0.88807383397711526, -0.4597008433809831, 0}, 0.057142857142857141},
  {{0.4597008433809831, 0, 0.88807383397711526}, 0.057142857142857141},
  {{0.4597008433809831, 0, -0.88807383397711526}, 0.057142857142857141},
  {{0.88807383397711526, 0, 0.4597008433809831}, 0.057142857142857141},
  {{0.88807383397711526, 0, -0.4597008433809831}, 0.057142857142857141},
  {{0, 0.4597008433809831, 0.88807383397711526}, 0.057142857142857141},
  {{0, 0.4597008433809831, -0.88807383397711526}, 0.057142857142857141},
  {{0, 0.88807383397711526, 0.4597008433809831}, 0.057142857142857141},
  {{0, 0.88807383397711526, -0.4597008433809831}, 0.057142857142857141},
};
using Directions=std::span<const FourierMode>;
constexpr Directions shell98[]={angles14, angular_modes, angular_modes, angular_modes, angles14, angles6, angles6, angles6};
constexpr Directions shell124[]={angles14, angles38, angular_modes, angular_modes, angular_modes, coarse_angles, angles14, angles6};
const Directions* fourier_shell_rule(){
  const char* grid=std::getenv("LOUPDFT_MOLECULAR_FOURIER_GRID");
  if(!grid || std::strcmp(grid,"200")==0)return nullptr;
  if(std::strcmp(grid,"98")==0)return shell98;
  LDFT_REQUIRE(std::strcmp(grid,"124")==0,"Fourier grid must be 98, 124, or 200 modes");
  return shell124;
}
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
template<class T> void pack_factor_rows(Device& dev,int stride,int first,int rows,int count,
                                         const double* eigen,const double* rotated,T* output){
  parallel_for(dev,i64(rows)*count,[=] __device__(i64 i){
    const int r=i%rows,col=i/rows;
    output[i64(r)*count+col]=static_cast<T>(rotated[first+r+i64(col)*stride]/sqrt(eigen[first+r]));
  });
}
// Preserve the existing batch size on memory-constrained devices.
float* optional_float_panel(Device& dev,bool narrow,size_t entries){
  auto& arena=dev.arena();
  const size_t aligned=(arena.used()+255)&~size_t(255);
  if(!narrow || aligned>arena.capacity() || entries>(arena.capacity()-aligned)/sizeof(float))
    return nullptr;
  return arena.alloc<float>(entries);
}
void upload_factor_rows(Device& dev,FILE* file,bool narrow,i64 offset,size_t entries,
                        double* packed,float* device_float,std::vector<double>& host_double,
                        std::vector<float>& host_float){
  if(narrow && device_float){
    host_float.resize(entries);
    row_io(file,offset,host_float.data(),entries,false);
    dev.upload(device_float,host_float.data(),entries*sizeof(float));
    parallel_for(dev,entries,[=] __device__(i64 i){packed[i]=double(device_float[i]);});
    return;
  }
  host_double.resize(entries);
  factor_read(file,narrow,offset,host_double.data(),entries,host_float);
  dev.upload(packed,host_double.data(),entries*sizeof(double));
}
void load_factor_batch(Device& dev,const MolecularFit::Channel& ch,int row,int rows,int count,
                       double* packed,float* device_float,std::vector<double>& host_double,
                       std::vector<float>& host_float){
  const int boundary=ch.rows-ch.precise_rows;
  const int leading=std::clamp(boundary-row,0,rows);
  if(leading)
    upload_factor_rows(dev,ch.factors.get(),ch.narrow,i64(row)*count,i64(leading)*count,
                       packed,device_float,host_double,host_float);
  if(rows>leading)
    upload_factor_rows(dev,ch.precise_factors.get(),false,i64(row+leading-boundary)*count,
                       i64(rows-leading)*count,packed+i64(leading)*count,nullptr,host_double,host_float);
}
void pack_density(Device& dev,const int* ids,int count,int n,const double* density,double* packed){
  parallel_for(dev,count,[=] __device__(i64 i){
    int p=ids[i],a=int((sqrt(8.*p+1)-1)*.5),b=p-i64(a)*(a+1)/2;
    packed[i]=density[a+i64(b)*n]+(a==b?0.:density[b+i64(a)*n]);
  });
}
void contract_charge_block(Device& dev,int count,int rows,const double* packed,
                           const double* d,double* charges,double* packed_j){
  const double one=1.,zero=0.;
  LDFT_LIB("RI auxiliary charges",cublasDgemv(dev.blas(),CUBLAS_OP_T,count,rows,
           &one,packed,count,d,1,&zero,charges,1));
  if(packed_j)LDFT_LIB("RI packed Coulomb",cublasDgemv(dev.blas(),CUBLAS_OP_N,count,rows,
                      &one,packed,count,charges,1,&one,packed_j,1));
}
void coulomb_metric_weights(Device& dev,const double* q,int a,int b,int m,int l,double* dots){
  parallel_for(dev,m*l,[=] __device__(i64 i){dots[i]=-.5*q[a+i/l]*q[b+i%l];});
}
enum class ChargeBackend { cuda, host, mapped };
ChargeBackend charge_backend(){
  const char* name=std::getenv("LOUPDFT_MOLECULAR_J_BACKEND");
  if(!name || std::strcmp(name,"cuda")==0)return ChargeBackend::cuda;
  if(std::strcmp(name,"host-map")==0)return ChargeBackend::mapped;
  LDFT_REQUIRE(std::strcmp(name,"host-overlap")==0,"unknown molecular J backend");
  return ChargeBackend::host;
}
void read_charge_factors(Device& dev,const MolecularFit::Channel& channel,int count,int batch,
                         double* packed,const double* density,double* charges,double* j,
                         std::vector<double>& host){
  if(channel.raw_charge){
    // q = U lambda^-1 U^T A d. Rotating the charge vector once avoids rotating all AO pairs.
    int aux=channel.auxiliary_size,rank=channel.rows;
    int width=std::min<i64>(count,i64(count)*batch/aux);

    const double one=1.,zero=0.;
    ArenaScope temp(dev.arena());
    if(width==0){width=1;packed=dev.arena().alloc<double>(aux);}
    auto* q=dev.arena().alloc_zero<double>(aux);
    auto visit=[&](bool transpose){
      for(int first=0;first<count;first+=width){
        const int cols=std::min(width,count-first);
        host.resize(i64(aux)*cols);
        row_io(channel.factors.get(),i64(aux)*first,host.data(),host.size(),false);
        dev.upload(packed,host.data(),host.size()*sizeof(double));
        if(transpose){
          LDFT_LIB("raw Coulomb matrix",cublasDgemv(dev.blas(),CUBLAS_OP_T,aux,cols,
                   &one,packed,aux,q,1,&zero,j+first,1));
        }else{
          LDFT_LIB("raw Coulomb density",cublasDgemv(dev.blas(),CUBLAS_OP_N,aux,cols,
                   &one,packed,aux,density+first,1,&one,q,1));
        }
      }
    };
    visit(false);
    std::vector<double> input(aux),coeff(rank);
    dev.download(input.data(),q,size_t(aux)*sizeof(double));
    const auto& transform=channel.inverse_sqrt_columns;
    #pragma omp parallel for
    for(int r=0;r<rank;++r){
      const double* column=transform.data()+i64(r)*aux;
      double sum=0.;
      #pragma omp simd reduction(+:sum)
      for(int i=0;i<aux;++i)sum+=column[i]*input[i];
      coeff[r]=sum;
    }
    dev.upload(charges,coeff.data(),size_t(rank)*sizeof(double));
    if(j){
      #pragma omp parallel for
      for(int first=0;first<aux;first+=128){
        const int end=std::min(first+128,aux);
        std::fill(input.begin()+first,input.begin()+end,0.);
        for(int r=0;r<rank;++r){
          const double* column=transform.data()+i64(r)*aux;
          #pragma omp simd
          for(int i=first;i<end;++i)input[i]+=column[i]*coeff[r];
        }
      }
      dev.upload(q,input.data(),size_t(aux)*sizeof(double));
      visit(true);
    }
    return;
  }
  for(int row=0;row<channel.rows;row+=batch){
    int rows=std::min(batch,channel.rows-row);
    host.resize(i64(count)*rows);
    row_io(channel.factors.get(),i64(row)*count,host.data(),host.size(),false);
    dev.upload(packed,host.data(),host.size()*sizeof(double));
    contract_charge_block(dev,count,rows,packed,density,charges+row,j);
  }
}
// For the separate FP64 Coulomb fit, its two contractions can run on the
// host while CUDA consumes the independent exchange file and occupied columns.
// Raw rows are auxiliary integrals for one primary pair, contiguous in memory.
std::vector<double> raw_host_coulomb(const MolecularFit::Channel& channel,const std::vector<double>& density,
                                      const double* factors){
  const int count=density.size(),aux=channel.auxiliary_size,rank=channel.rows;
  const int threads=std::max(1,std::min(count,omp_get_max_threads()));
  std::vector<double> partial(i64(threads)*aux),charge(aux),coeff(rank),q(aux),result(count);
  #pragma omp parallel num_threads(threads)
  {
    auto* sums=partial.data()+i64(omp_get_thread_num())*aux;
    #pragma omp for schedule(static)
    for(int pair=0;pair<count;++pair){
      const double* col=factors+i64(pair)*aux;
      const double d=density[pair];
      #pragma omp simd
      for(int i=0;i<aux;++i)sums[i]+=col[i]*d;
    }
  }
  for(int t=0;t<threads;++t)
    for(int i=0;i<aux;++i)charge[i]+=partial[i+i64(t)*aux];
  const auto& transform=channel.inverse_sqrt_columns;
  #pragma omp parallel for
  for(int r=0;r<rank;++r){
    const auto* col=transform.data()+i64(r)*aux;
    double sum=0.;
    #pragma omp simd reduction(+:sum)
    for(int i=0;i<aux;++i)sum+=col[i]*charge[i];
    coeff[r]=sum;
  }
  #pragma omp parallel for
  for(int first=0;first<aux;first+=128){
    const int end=std::min(first+128,aux);
    for(int r=0;r<rank;++r){
      const auto* col=transform.data()+i64(r)*aux;
      #pragma omp simd
      for(int i=first;i<end;++i)q[i]+=col[i]*coeff[r];
    }
  }
  #pragma omp parallel for schedule(static)
  for(int pair=0;pair<count;++pair){
    const double* col=factors+i64(pair)*aux;
    double sum=0.;
    #pragma omp simd reduction(+:sum)
    for(int i=0;i<aux;++i)sum+=col[i]*q[i];
    result[pair]=sum;
  }
  return result;
}
std::vector<double> host_coulomb(const MolecularFit::Channel& channel,std::vector<double> density,bool mapped){
  const int count=density.size(),batch=4;
  const size_t bytes=size_t(count)*(channel.raw_charge?channel.auxiliary_size:channel.rows)*sizeof(double);
  auto unmap=[bytes](void* ptr){munmap(ptr,bytes);};
  std::unique_ptr<void,decltype(unmap)> mapping(nullptr,unmap);
  if(mapped || channel.raw_charge){
    void* ptr=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fileno(channel.factors.get()),0);
    LDFT_REQUIRE(ptr!=MAP_FAILED,"could not map the Coulomb factors: "<<std::strerror(errno));
    mapping.reset(ptr);
  }
  if(channel.raw_charge)
    return raw_host_coulomb(channel,density,static_cast<const double*>(mapping.get()));
  std::vector<double> result(count),panel(mapped?0:i64(count)*batch);
  for(int row=0;row<channel.rows;row+=batch){
    int rows=std::min(batch,channel.rows-row);
    const double* data=mapped?static_cast<const double*>(mapping.get())+i64(row)*count:panel.data();
    if(!mapped)row_io(channel.factors.get(),i64(row)*count,panel.data(),i64(rows)*count,false);
    double charge[batch]={};
    #pragma omp parallel for
    for(int r=0;r<rows;++r){
      double sum=0.;const double* values=data+i64(r)*count;
      #pragma omp simd reduction(+:sum)
      for(int i=0;i<count;++i)sum+=values[i]*density[i];
      charge[r]=sum;
    }
    #pragma omp parallel for
    for(int first=0;first<count;first+=4096){
      const int end=std::min(count,first+4096);
      for(int r=0;r<rows;++r){
        const double* values=data+i64(r)*count;
        #pragma omp simd
        for(int i=first;i<end;++i)result[i]+=values[i]*charge[r];
      }
    }
  }
  return result;
}
template<class T> void unpack(Device& dev,const int* pair,int count,int n,const double* packed,T* matrix){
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

MolecularFit::Channel MolecularFit::factor(const GaussianMolecule& mol,double w,bool keep_transform,bool charge_basis){
  ArenaScope scope(dev.arena()); auto& ar=dev.arena();
  FitBasis host(mol,compact_long && w>0,charge_basis); DeviceBasis bas(dev,host);
  const int na=host.functions.size();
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
  if(charge_basis && keep_transform && charge_force_budget>0.){
    parallel_for(dev,na,[=] __device__(i64 i){eigen[i]=sqrt(fabs(metric[i+i*na]));});
    charge_metric_norms.resize(na);
    dev.download(charge_metric_norms.data(),eigen,na*sizeof(double));
  }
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
  const bool trace=std::getenv("LOUPDFT_FIT_TIMING")!=nullptr;
  const char* storage=charge_basis?"fp64":std::getenv("LOUPDFT_MOLECULAR_RI_STORAGE");
  const bool hybrid=storage && std::strcmp(storage,"hybrid")==0;
  const bool single=storage && std::strcmp(storage,"fp32")==0;
  LDFT_REQUIRE(!storage || single || hybrid || std::strcmp(storage,"fp64")==0,
               "RI storage must be fp64, fp32 or hybrid");
  // The largest metric eigenvalues carry most of the Coulomb charge.
  // Keep their rows contiguous in FP64 for both SCF and analytic gradients.
  const int precise=hybrid && rank>1?(rank+9)/10:0,leading=rank-precise;
  const bool narrow=single || precise>0;
  if(trace)std::fprintf(stderr,"RI omega %.1f rank %d pairs %zu scratch %.3f GiB precise tail %d\n",
                       w,rank,pairs.size(),double(pairs.size())*(leading*(narrow?4.:8.)+precise*8.)/(1ULL<<30),precise);
  const char* factor_directory=charge_basis?std::getenv("LOUPDFT_MOLECULAR_J_SCRATCH"):nullptr;
  Channel result{nullptr,narrow,rank,na,{},nullptr,precise};
  const char* representation=charge_basis?std::getenv("LOUPDFT_MOLECULAR_J_FACTORS"):nullptr;
  result.raw_charge=representation && std::strcmp(representation,"raw")==0;
  LDFT_REQUIRE(!representation || result.raw_charge || std::strcmp(representation,"whitened")==0,
               "unknown molecular J factor representation");
  auto factor_file=[&](size_t bytes){
    if(bytes<=factor_ram_remaining){
      int fd=memfd_create("loupdft-ri",MFD_CLOEXEC);
      if(fd>=0){
        FILE* file=fdopen(fd,"w+b");
        if(file){
          factor_ram_remaining-=bytes;
          if(trace)std::fprintf(stderr,"RI anonymous factors %.3f GiB\n",double(bytes)/(1ULL<<30));
          return File(file);
        }
        close(fd);
      }
    }
    return scratch_file(factor_directory);
  };
  result.factors=factor_file(pairs.size()*(result.raw_charge?na:leading)*(narrow?sizeof(float):sizeof(double)));
  LDFT_REQUIRE(result.factors,"could not create a private RI scratch file");
  if(result.raw_charge)reserve_scratch(result.factors.get(),i64(na)*pairs.size());
  else if(narrow)reserve_scratch<float>(result.factors.get(),i64(leading)*pairs.size());
  else reserve_scratch(result.factors.get(),i64(leading)*pairs.size());
  if(precise){
    result.precise_factors=factor_file(pairs.size()*precise*sizeof(double));
    LDFT_REQUIRE(result.precise_factors,"could not create precise RI scratch");
    reserve_scratch(result.precise_factors.get(),i64(precise)*pairs.size());
  }
  int tile=std::min<int>(pairs.size(),pair_tile);
  auto* indices=ar.alloc<int>(tile);
  auto* order=upload(dev,host.evaluation_order());
  auto *raw=ar.alloc<double>(i64(na)*tile), *rot=result.raw_charge?nullptr:ar.alloc<double>(i64(rank)*tile);
  int whitening_bits=0;
  if(!charge_basis){
    if(const char* value=std::getenv("LOUPDFT_MOLECULAR_K_WHITEN_BITS")){
      char* end=nullptr;long bits=std::strtol(value,&end,10);
      const char* mode=std::getenv("LOUPDFT_MOLECULAR_GEMM");
      LDFT_REQUIRE(coulomb.rows && mode && std::strcmp(mode,"emulated")==0 && end!=value && *end=='\0'
                   && (bits==40 || bits==48),"K whitening requires separate Coulomb factors, emulated GEMM and 40 or 48 bits");
      whitening_bits=static_cast<int>(bits);
    }
  }
  auto write_factors = [&]<class T>(){
    FactorWriter<T> writer(result.factors.get(),leading,int(pairs.size()),tile);
    std::unique_ptr<FactorWriter<double>> tail;
    if(precise)tail=std::make_unique<FactorWriter<double>>(result.precise_factors.get(),precise,int(pairs.size()),tile);
    std::vector<double> tail_buf(size_t(precise)*tile);
    auto *output=ar.alloc<T>(i64(leading)*tile);
    std::vector<T> buf(size_t(leading)*tile);
    using Clock=std::chrono::steady_clock;
    const bool profile=std::getenv("LOUPDFT_FIT_SETUP_PROFILE")!=nullptr;
    auto started=Clock::now();
    double integral_s=0.,rotation_s=0.,pack_s=0.,download_s=0.,writer_s=0.;
    int samples=0;
    for(int first=0;first<int(pairs.size());first+=tile){
      int count=std::min<int>(tile,pairs.size()-first);
      // Synchronize a sparse sample of tiles. Measure writes on every tile to
      // include the panel flushes regardless of their cadence.
      const bool sample=profile && (first/tile)%127==0;
      Clock::time_point mark;
      auto checkpoint=[&](double& sum){
        if(sample){
          dev.sync();
          const auto now=Clock::now();
          sum+=std::chrono::duration<double>(now-mark).count();
          mark=now;
        }
      };
      dev.upload(indices,pairs.data()+first,count*sizeof(int));
      if(sample){dev.sync();mark=Clock::now();++samples;}
      LDFT_CUDA(fit_three_center_ordered(dev.stream(),bas.g,bas.ps,bas.f,bas.t,na,0,count,w,raw,indices,order));
      checkpoint(integral_s);
      product(dev,true,false,rank,count,na,1.,metric+i64(skip)*na,na,raw,na,0.,rot,rank);
      checkpoint(rotation_s);
      pack_factor_rows(dev,rank,0,leading,count,eigen+skip,rot,output);
      if(precise)pack_factor_rows(dev,rank,leading,precise,count,eigen+skip,rot,raw);
      checkpoint(pack_s);
      dev.download(buf.data(),output,size_t(leading)*count*sizeof(T));
      if(precise)dev.download(tail_buf.data(),raw,size_t(precise)*count*sizeof(double));
      checkpoint(download_s);
      if(profile)mark=Clock::now();
      writer.append(first,count,buf.data());
      if(precise)tail->append(first,count,tail_buf.data());
      if(profile)writer_s+=std::chrono::duration<double>(Clock::now()-mark).count();
      if(trace && (first==0 || (first/tile)%256==0))
        std::fprintf(stderr,"RI pairs %d/%zu wall %.3f s\n",first+count,pairs.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count());
    }
    if(profile)std::fprintf(stderr,
        "RI setup profile omega %.1f sampled tiles %d integral %.6f rotation %.6f pack %.6f download %.6f s; all tiles writer %.6f total %.6f s\n",
        w,samples,integral_s,rotation_s,pack_s,download_s,writer_s,
        std::chrono::duration<double>(Clock::now()-started).count());
  };
  int original_cap=0;
  if(whitening_bits){
    LDFT_LIB("original whitening mantissa cap",cublasGetFixedPointEmulationMaxMantissaBitCount(dev.blas(),&original_cap));
    dev.set_gemm_emulation(3,whitening_bits);
    if(trace)std::fprintf(stderr,"K factor whitening at %d mantissa bits\n",whitening_bits);
  }
  if(result.raw_charge){
    std::vector<double> buf(i64(na)*tile);
    for(int first=0;first<int(pairs.size());first+=tile){
      int count=std::min<int>(tile,pairs.size()-first);
      dev.upload(indices,pairs.data()+first,count*sizeof(int));
      LDFT_CUDA(fit_three_center_ordered(dev.stream(),bas.g,bas.ps,bas.f,bas.t,na,0,count,w,raw,indices,order));
      dev.download(buf.data(),raw,i64(na)*count*sizeof(double));
      row_io(result.factors.get(),i64(first)*na,buf.data(),i64(na)*count,true);
    }
  }else if(narrow)write_factors.template operator()<float>();
  else write_factors.template operator()<double>();
  if(whitening_bits){
    LDFT_LIB("restore whitening mantissa cap",cublasSetFixedPointEmulationMaxMantissaBitCount(dev.blas(),original_cap));
    dev.set_gemm_emulation(3,0);
  }
  if(keep_transform || result.raw_charge){
    auto* kept=metric+i64(skip)*na;
    parallel_for(dev,i64(na)*rank,[=] __device__(i64 i){kept[i]/=sqrt(eigen[skip+i/na]);});
    result.inverse_sqrt_columns.resize(i64(na)*rank);
    dev.download(result.inverse_sqrt_columns.data(),kept,result.inverse_sqrt_columns.size()*sizeof(double));
  }
  return result;
}

MolecularFit::MolecularFit(Device& d,const GaussianMolecule& mol,double tol,bool need_gradient):
    MolecularFit(d,mol,tol,need_gradient,Purpose::hybrid){}
MolecularFit::MolecularFit(Device& d,const GaussianMolecule& mol,double tol,bool need_gradient,Purpose purpose):
    dev(d),n(mol.orbitals.size()),occ(mol.nocc){
  if(const char* limit=std::getenv("LOUPDFT_MOLECULAR_FACTOR_RAM_MIB")){
    char* end=nullptr;
    errno=0;
    auto mib=std::strtoull(limit,&end,10);
    LDFT_REQUIRE(*limit>='0' && *limit<='9' && *end=='\0' && !errno && mib<=(SIZE_MAX>>20),
                 "invalid molecular factor RAM budget in MiB");
    factor_ram_remaining=size_t(mib)<<20;
  }
  if(const char* mode=std::getenv("LOUPDFT_MOLECULAR_LONG_AUX")){
    compact_long=std::strcmp(mode,"atomic")==0;
    LDFT_REQUIRE(compact_long || std::strcmp(mode,"full")==0,"unknown long-range auxiliary basis");
  }
  if(const char* mode=std::getenv("LOUPDFT_MOLECULAR_LONG_EXCHANGE")){
    if(std::strcmp(mode,"fourier")==0){
      fourier_basis=upload(dev,mol.orbitals);
      fourier_primitives=upload(dev,mol.primitives);
      fourier_owners=upload(dev,mol.ao_to_atom);
    }else LDFT_REQUIRE(std::strcmp(mode,"ri")==0,"unknown long-range exchange method");
  }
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
  if(purpose==Purpose::seed_coulomb){
    coulomb=factor(mol,0.,false,true);
    return;
  }
  if(const char* value=std::getenv("LOUPDFT_MOLECULAR_J_FORCE_BUDGET_MEV_A")){
    char* end=nullptr;double budget=std::strtod(value,&end);
    LDFT_REQUIRE(end!=value && *end=='\0' && budget>=0. && std::isfinite(budget),"invalid Coulomb force budget");
    charge_force_budget=budget*.529177210903/27211.386245988;
  }
  if(const char* basis=std::getenv("LOUPDFT_MOLECULAR_COULOMB_BASIS")){
    if(std::strcmp(basis,"jfit")==0){
      auto started=std::chrono::steady_clock::now();
      coulomb=factor(mol,0.,need_gradient,true);
      if(std::getenv("LOUPDFT_FIT_TIMING"))
        std::fprintf(stderr,"separate J factor setup %s %.3f s\n",coulomb.raw_charge?"raw":"whitened",
          std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count());
    }
    else LDFT_REQUIRE(std::strcmp(basis,"jkfit")==0,"Coulomb basis must be jfit or jkfit");
  }
  LDFT_REQUIRE(charge_force_budget==0. || coulomb.rows,"Coulomb force screening requires the separate JFIT basis");
  for(int channel=0;channel<(fourier_basis?1:2);++channel) channels[channel]=factor(mol,omega[channel],need_gradient);
}

void MolecularFit::add_fourier_exchange(const double* occupied,double* k,double* grad,bool coarse){
  ArenaScope scope(dev.arena());
  auto& ar=dev.arena();
  const i64 nn=i64(n)*n,nc=i64(n)*occ;
  auto* b=ar.alloc<double>(2*nn);
  auto* bc=ar.alloc<double>(2*nc);
  auto* h=grad?ar.alloc<double>(i64(occ)*occ):nullptr;
  auto* tmp=grad?ar.alloc<double>(nc):nullptr;
  const std::span<const double> nodes=coarse?std::span<const double>(coarse_radii):std::span<const double>(radii);
  const double* weights=coarse?coarse_weights:radial_weights;
  const auto* shells=fourier_shell_rule();
  const Directions uniform=coarse?Directions(coarse_angles):Directions(angular_modes);
  for(size_t r=0;r<nodes.size();++r)for(auto mode:(!coarse && shells?shells[r]:uniform)){
    for(double& component:mode.k)component*=nodes[r];
    mode.weight*=weights[r]*exchange[1];
    LDFT_CUDA(fourier_pair_matrix(dev.stream(),fourier_basis,fourier_primitives,n,mode,b,nullptr,nullptr));
    for(int z=0;z<2;++z)product(dev,false,false,n,occ,n,1.,b+z*nn,n,occupied,n,0.,bc+z*nc,n);
    if(k)product(dev,false,true,n,n,2*occ,2*mode.weight,bc,n,bc,n,1.,k,n);
    if(grad){
      for(int z=0;z<2;++z){
        product(dev,true,false,occ,occ,n,1.,occupied,n,bc+z*nc,n,0.,h,occ);
        product(dev,false,false,n,occ,occ,1.,occupied,n,h,occ,0.,tmp,n);
        product(dev,false,true,n,n,occ,1.,tmp,n,occupied,n,0.,b+z*nn,n);
      }
      LDFT_CUDA(fourier_pair_matrix(dev.stream(),fourier_basis,fourier_primitives,n,mode,b,fourier_owners,grad));
    }
  }
}

void MolecularFit::build_coulomb(const double* density,double* j){
  LDFT_REQUIRE(coulomb.rows>0,"charge-only build requires a separate Coulomb basis");
  ArenaScope scope(dev.arena());auto& ar=dev.arena();
  const int count=pairs.size(),batch=std::min(4,coulomb.rows);
  auto* ids=upload(dev,pairs);
  auto* packed_density=ar.alloc<double>(count);
  pack_density(dev,ids,count,n,density,packed_density);
  auto* packed_j=ar.alloc_zero<double>(count);
  const auto backend=charge_backend();
  if(backend==ChargeBackend::cuda){
    auto* packed=ar.alloc<double>(i64(count)*batch);
    auto* charges=ar.alloc<double>(coulomb.rows);
    std::vector<double> buffer;
    read_charge_factors(dev,coulomb,count,batch,packed,packed_density,charges,packed_j,buffer);
  }else{
    std::vector<double> d(count);
    dev.download(d.data(),packed_density,count*sizeof(double));
    const auto result=host_coulomb(coulomb,std::move(d),backend==ChargeBackend::mapped);
    dev.upload(packed_j,result.data(),count*sizeof(double));
  }
  dev.zero(j,i64(n)*n*sizeof(double));
  unpack(dev,ids,count,n,packed_j,j);
}

void MolecularFit::build(const double* density,const double* occupied,double* j,double* k,bool single_exchange,bool coarse_fourier,bool tensor_exchange){
  build(density,occupied,j,k,single_exchange,coarse_fourier,tensor_exchange,false);
}

void MolecularFit::build(const double* density,const double* occupied,double* j,double* k,
                         bool single_exchange,bool coarse_fourier,bool tensor_exchange,bool compress_ri){
  LDFT_REQUIRE(!compress_ri || !single_exchange,"compressed RI projection requires FP64 arithmetic");
  {
    ArenaScope scope(dev.arena());auto& ar=dev.arena();int count=pairs.size();
    auto* ids=upload(dev,pairs);
    i64 nn=i64(n)*n;
    auto* b=ar.alloc_zero<double>(nn);
    auto* charges=ar.alloc<double>(std::max(4,coulomb.rows));
    auto* packed_density=ar.alloc<double>(count);
    const int dimension=n;
    pack_density(dev,ids,count,n,density,packed_density);
    const i64 row_size=i64(n)*occ;
    auto* action=compress_ri?ar.alloc_zero<double>(row_size):nullptr;
    auto* projection=compress_ri?ar.alloc<double>(4LL*occ*occ):nullptr;
    const size_t aligned=(ar.used()+255)&~size_t(255);
    const size_t room=ar.capacity()>aligned ? ar.capacity()-aligned : 0;
    const int batch=static_cast<int>(std::clamp<size_t>((room>255?room-255:0)/((row_size+count)*sizeof(double)),1,4));
    auto* packed=ar.alloc<double>(i64(count)*batch);
    auto* bc=ar.alloc<double>(row_size*batch);
    // In early SCF the same workspace holds FP32 matrices in disjoint halves.
    auto* b32=reinterpret_cast<float*>(b);
    auto* increment=b32+nn;
    auto* bc32=reinterpret_cast<float*>(bc);
    auto* occupied32=bc32+row_size*batch;
    if(single_exchange)
      parallel_for(dev,row_size,[=] __device__(i64 i){occupied32[i]=float(occupied[i]);});
    auto compute=CUBLAS_COMPUTE_32F_PEDANTIC;
    if(tensor_exchange){
      const char* mode=std::getenv("LOUPDFT_MOLECULAR_RI_MATRIX");
      compute=mode && std::strcmp(mode,"bf16x9")==0?CUBLAS_COMPUTE_32F_EMULATED_16BFX9:CUBLAS_COMPUTE_32F_FAST_TF32;
    }
    const float single_one=1.f,single_zero=0.f;
    std::vector<float> packed_host;
    std::vector<double> buf;
    float* device_float=optional_float_panel(dev,channels[0].narrow,i64(count)*batch);
    if(channels[0].narrow && std::getenv("LOUPDFT_FIT_TIMING"))
      std::fprintf(stderr,"RI factor upload %s, batch %d rows\n",device_float?"FP32":"FP64",batch);
    dev.zero(j,nn*sizeof(double));dev.zero(k,nn*sizeof(double));
    std::future<std::vector<double>> host_j;
    const auto backend=charge_backend();
    if(backend!=ChargeBackend::cuda){
      LDFT_REQUIRE(coulomb.rows && !coulomb.narrow,"host-overlap J requires separate FP64 Coulomb factors");
      std::vector<double> host_density(count);
      dev.download(host_density.data(),packed_density,count*sizeof(double));
      host_j=std::async(std::launch::async,host_coulomb,std::cref(coulomb),std::move(host_density),backend==ChargeBackend::mapped);
    }else if(coulomb.rows)read_charge_factors(dev,coulomb,count,batch,packed,packed_density,charges,j,buf);
    for(int ch=0;ch<2;++ch) for(int row=0;row<channels[ch].rows;++row){
      const int slot=row%batch;
      if(slot==0){
        const int rows=std::min(batch,channels[ch].rows-row);
        load_factor_batch(dev,channels[ch],row,rows,count,
                           packed,device_float,buf,packed_host);
        if(ch==0 && !coulomb.rows)
          contract_charge_block(dev,count,rows,packed,packed_density,charges,j);
      }
      if(single_exchange){
        unpack(dev,ids,count,n,packed+i64(slot)*count,b32);
        LDFT_LIB("RI occupied FP32",cublasGemmEx(dev.blas(),CUBLAS_OP_N,CUBLAS_OP_N,n,occ,n,
                 &single_one,b32,CUDA_R_32F,n,occupied32,CUDA_R_32F,n,&single_zero,
                 bc32+slot*row_size,CUDA_R_32F,n,compute,CUBLAS_GEMM_DEFAULT));
      }else{
        unpack(dev,ids,count,n,packed+i64(slot)*count,b);
        product(dev,false,false,n,occ,n,1.,b,n,occupied,n,0.,bc+slot*row_size,n);
      }
      if(slot+1==batch || row+1==channels[ch].rows){
        // Concatenating BC columns sums independent auxiliary-row exchange products.
        const int columns=(slot+1)*occ;
        const double alpha=2*exchange[ch],one=1.;
        if(single_exchange){
          const float scale=float(alpha);
          LDFT_LIB("RI exchange FP32",cublasGemmEx(dev.blas(),CUBLAS_OP_N,CUBLAS_OP_T,n,n,columns,
                   &scale,bc32,CUDA_R_32F,n,bc32,CUDA_R_32F,n,&single_zero,increment,CUDA_R_32F,n,
                   compute,CUBLAS_GEMM_DEFAULT));
          parallel_for(dev,nn,[=] __device__(i64 i){k[i]+=double(increment[i]);});
        }else if(compress_ri){
          // Accumulate KC = sum_P alpha (B_P C) [(B_P C)^T C].
          product(dev,true,false,columns,occ,n,1.,bc,n,occupied,n,0.,projection,columns);
          product(dev,false,false,n,occ,columns,alpha,bc,n,projection,columns,1.,action,n);
        }else if(dev.begin_gemm(double(n)*n*columns)){
          LDFT_LIB("RI emulated exchange",cublasDgemm(dev.blas(),CUBLAS_OP_N,CUBLAS_OP_T,
                   n,n,columns,&alpha,bc,n,bc,n,&one,k,n));
          dev.end_gemm();
        }else{
          LDFT_LIB("RI symmetric exchange",cublasDsyrk(dev.blas(),CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,
                   n,columns,&alpha,bc,n,&one,k,n));
        }
      }
    }
    // The lower triangle is complete for both BLAS paths, including partial final batches.
    // Unscreened entries of b are overwritten; screened entries have stayed zero.
    if(host_j.valid()){
      const auto result=host_j.get();
      dev.upload(j,result.data(),count*sizeof(double));
    }
    if(single_exchange)dev.zero(b,nn*sizeof(double));
    unpack(dev,ids,count,n,j,b);
    dev.copy(j,b,nn*sizeof(double));
    if(compress_ri){
      // M=C^T K C=L L^T. The operator (KC L^-T)(KC L^-T)^T agrees on C.
      product(dev,true,false,occ,occ,n,1.,occupied,n,action,n,0.,projection,occ);
      int work_size;
      LDFT_LIB("RI compression workspace",cusolverDnDpotrf_bufferSize(dev.solver(),CUBLAS_FILL_MODE_LOWER,
               occ,projection,occ,&work_size));
      auto* info=ar.alloc<int>(1);
      auto* work=work_size<=nn?b:ar.alloc<double>(work_size);
      LDFT_LIB("RI compression metric",cusolverDnDpotrf(dev.solver(),CUBLAS_FILL_MODE_LOWER,occ,
               projection,occ,work,work_size,info));
      int status;dev.download(&status,info,sizeof(status));
      LDFT_REQUIRE(status==0,"RI compression metric is not positive definite, info "<<status);
      const double one=1.;
      LDFT_LIB("RI compression solve",cublasDtrsm(dev.blas(),CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_LOWER,
               CUBLAS_OP_T,CUBLAS_DIAG_NON_UNIT,n,occ,&one,projection,occ,action,n));
      product(dev,false,true,n,n,occ,1.,action,n,action,n,0.,k,n);
    }else
    parallel_for(dev,nn,[=] __device__(i64 i){
      int row=i%dimension,col=i/dimension;
      if(row<col)k[i]=k[col+i64(row)*dimension];
    });
  }
  if(fourier_basis)add_fourier_exchange(occupied,k,nullptr,coarse_fourier);
}

MolecularFit::File MolecularFit::occupied_coefficients(const Channel& channel,const double* occupied){
  const int aux=channel.auxiliary_size;
  const i64 oo=i64(occ)*occ;
  const int rank=channel.rows, count=pairs.size();
  LDFT_REQUIRE(channel.inverse_sqrt_columns.size()==size_t(aux)*rank,"missing RI metric transform for gradient");
  File file=scratch_file();
  LDFT_REQUIRE(file,"unable to open RI occupied coefficient scratch");
  reserve_scratch(file.get(),i64(aux)*oo);
  auto& ar=dev.arena();
  {
    ArenaScope temp(ar);
    auto* ids=upload(dev,pairs);
    auto* packed=ar.alloc<double>(count);
    auto* b=ar.alloc_zero<double>(i64(n)*n);
    auto* bc=ar.alloc<double>(i64(n)*occ);
    auto* h=ar.alloc<double>(oo);
    std::vector<float> packed_host;
    std::vector<double> row,projected(oo);
    float* device_float=optional_float_panel(dev,channel.narrow,count);
    for(int r=0;r<rank;++r){
      load_factor_batch(dev,channel,r,1,count,
                         packed,device_float,row,packed_host);
      unpack(dev,ids,count,n,packed,b);
      product(dev,false,false,n,occ,n,1.,b,n,occupied,n,0.,bc,n);
      product(dev,true,false,occ,occ,n,1.,occupied,n,bc,n,0.,h,occ);
      dev.download(projected.data(),h,oo*sizeof(double));
      row_io(file.get(),r*oo,projected.data(),oo,true);
    }
  }
  // Apply the remaining inverse square root after projection: each retained
  // row has occ^2 entries here instead of one entry for every screened AO pair.
  // Each column tile is read in full before its own locations are overwritten.
  ArenaScope temp(ar);
  const int tile=std::min<i64>(pair_tile,oo);
  auto* transform=upload(dev,channel.inverse_sqrt_columns);
  auto* input=ar.alloc<double>(i64(rank)*tile);
  auto* output=ar.alloc<double>(i64(aux)*tile);
  std::vector<double> buf(i64(aux)*tile);
  for(i64 first=0;first<oo;first+=tile){
    const int width=std::min<i64>(tile,oo-first);
    for(int r=0;r<rank;++r)
      row_io(file.get(),r*oo+first,buf.data()+i64(r)*width,width,false);
    dev.upload(input,buf.data(),i64(rank)*width*sizeof(double));
    product(dev,false,true,width,aux,rank,1.,input,width,transform,aux,0.,output,width);
    dev.download(buf.data(),output,i64(aux)*width*sizeof(double));
    for(int a=0;a<aux;++a)
      row_io(file.get(),a*oo+first,buf.data()+i64(a)*width,width,true);
  }
  return file;
}

// For a charge-only fit, q = M^{-1} A D. The two gradient terms are
// q^T (dA) D and -q^T (dM) q/2, with no occupied-pair matrices.
void MolecularFit::coulomb_gradient(const GaussianMolecule& mol,const double* density,double* grad,
                                    const std::vector<int>& ordered){
  ArenaScope scope(dev.arena());auto& ar=dev.arena();
  const int count=pairs.size(),aux=coulomb.auxiliary_size,rank=coulomb.rows;
  auto* ids=upload(dev,pairs);
  auto* q=ar.alloc<double>(aux);
  {
    ArenaScope tmp(ar);
    auto* d=ar.alloc<double>(count);
    pack_density(dev,ids,count,n,density,d);
    auto* charges=ar.alloc<double>(rank);
    auto* packed=ar.alloc<double>(count);
    std::vector<double> host;
    read_charge_factors(dev,coulomb,count,1,packed,d,charges,nullptr,host);
    auto* transform=upload(dev,coulomb.inverse_sqrt_columns);
    const double one=1.,zero=0.;
    LDFT_LIB("Coulomb metric transform",cublasDgemv(dev.blas(),CUBLAS_OP_N,aux,rank,
             &one,transform,aux,charges,1,&zero,q,1));
  }
  FitBasis host(mol,false,true);DeviceBasis bas(dev,host);
  if(!ordered.empty())dev.upload(ids,ordered.data(),ordered.size()*sizeof(int));
  auto* ao_owner=upload(dev,mol.ao_to_atom);auto* aux_owner=upload(dev,host.owner);
  double *pref=nullptr,*local=nullptr,cutoff=0.;
  if(charge_force_budget>0.){
    pref=ar.alloc<double>(count);
    LDFT_CUDA(fit_charge_pair_bounds(dev.stream(),bas.g,bas.ps,ids,count,n,density,pref));
    std::vector<double> primary(count),aux_weights(aux);
    dev.download(primary.data(),pref,primary.size()*sizeof(double));
    dev.download(aux_weights.data(),q,aux_weights.size()*sizeof(double));
    for(int i=0;i<aux;++i)aux_weights[i]=std::abs(aux_weights[i])*charge_metric_norms.at(i);
    cutoff=charge_screen_cutoff(primary,ordered.empty()?pairs:ordered,mol.ao_to_atom,
                                aux_weights,host.owner,mol.nuclei.size(),charge_force_budget);
    if(cutoff>0. && !ordered.empty()){
      // Input pairs already have stable shell-shape order. Group by the exponent
      // of the density-weighted bound while preserving shape order within each bin.
      std::map<int,std::vector<int>> bins;
      for(int i=0;i<count;++i){
        int exponent;std::frexp(primary[i],&exponent);
        bins[exponent].push_back(i);
      }
      std::vector<int> sorted_ids;
      std::vector<double> sorted_bounds;
      sorted_ids.reserve(count);sorted_bounds.reserve(count);
      for(const auto& bin:bins)for(int i:bin.second){
        sorted_ids.push_back(ordered[i]);sorted_bounds.push_back(primary[i]);
      }
      dev.upload(ids,sorted_ids.data(),count*sizeof(int));
      dev.upload(pref,sorted_bounds.data(),count*sizeof(double));
    }
    if(cutoff>0.)local=upload(dev,aux_weights);
    else pref=nullptr;
  }
  LDFT_CUDA(fit_charge_derivative_budgeted(dev.stream(),bas.g,bas.ps,host.constant,bas.f,bas.t,
            ao_owner,aux_owner,aux,ids,count,n,density,q,grad,pref,local,cutoff));
  const int block=std::min(32,aux);
  auto* dots=ar.alloc<double>(block*block);
  for(int b=0;b<aux;b+=block)for(int a=b;a<aux;a+=block){
    const int m=std::min(block,aux-a),l=std::min(block,aux-b);
    coulomb_metric_weights(dev,q,a,b,m,l,dots);
    LDFT_CUDA(fit_metric_derivative_tile(dev.stream(),bas.g,bas.ps,host.constant,bas.f,bas.t,
              aux_owner,a,m,b,l,0.,dots,grad));
  }
}

void MolecularFit::gradient(const GaussianMolecule& mol,const double* density,const double* occupied,double* grad){
  // At stationarity q=M^+ A.  Differentiate A^T M^+ A through 2 q dA - q^T dM q.
  // For exchange the occupied representation stores H_P = C^T q_P C.
  const bool timing=std::getenv("LOUPDFT_FIT_TIMING");
  using Clock=std::chrono::steady_clock;
  if(timing)dev.sync();
  auto start=Clock::now();
  auto report=[&](int channel,const char* phase){
    if(!timing)return;
    dev.sync();
    const auto end=Clock::now();
    std::fprintf(stderr,"RI gradient channel %d %s %.3f s\n",channel,phase,
                 std::chrono::duration<double>(end-start).count());
    start=end;
  };
  const char* order=std::getenv("LOUPDFT_MOLECULAR_DERIVATIVE_ORDER");
  const bool grouped=order && std::strcmp(order,"shape")==0;
  LDFT_REQUIRE(!order || grouped || std::strcmp(order,"triangular")==0,"unknown molecular derivative pair order");
  const auto ordered=grouped?group_derivative_pairs(mol,pairs):std::vector<int>{};
  if(coulomb.rows){coulomb_gradient(mol,density,grad,ordered);report(0,"separate Coulomb derivative");}
  if(fourier_basis){add_fourier_exchange(occupied,nullptr,grad);report(1,"Fourier exchange");}
  for(int ch=0;ch<(fourier_basis?1:2);++ch){
    File hs=occupied_coefficients(channels[ch],occupied);
    report(ch,"occupied coefficients");
    ArenaScope scope(dev.arena());auto& ar=dev.arena();
    FitBasis host(mol,compact_long && ch==1);DeviceBasis bas(dev,host);
    auto* ao_atom=upload(dev,mol.ao_to_atom);auto* aux_atom=upload(dev,host.owner);auto* ids=upload(dev,grouped?ordered:pairs);
    int count=pairs.size(),no=occ,na=host.functions.size(); i64 nn=i64(n)*n,oo=i64(no)*no;
    auto* tmp=ar.alloc<double>(i64(n)*no);auto* h=ar.alloc<double>(oo);auto* weight=ar.alloc<double>(nn);
    const bool shared_coulomb=ch==0 && !coulomb.rows;
    std::vector<double> hbuf(oo),rho(shared_coulomb?na:0);
    for(int a=0;a<na;++a){
      row_io(hs.get(),i64(a)*oo,hbuf.data(),oo,false);
      dev.upload(h,hbuf.data(),oo*sizeof(double));
      product(dev,false,false,n,no,no,1.,occupied,n,h,no,0.,tmp,n);
      product(dev,false,true,n,n,no,-2*exchange[ch],tmp,n,occupied,n,0.,weight,n);
      if(shared_coulomb){
        double charge=0.;
        for(int i=0;i<no;++i)charge+=2*hbuf[i+i64(i)*no];
        rho[a]=charge;
        parallel_for(dev,nn,[=] __device__(i64 i){weight[i]+=charge*density[i];});
      }
      LDFT_CUDA(fit_derivative(dev.stream(),bas.g,bas.ps,host.constant,bas.f,bas.t,ao_atom,aux_atom,a,ids,count,n,false,omega[ch],weight,grad));
    }
    report(ch,"three-center derivative");
    const int block=std::min(32,na);
    auto *left=ar.alloc<double>(block*oo),*charges=shared_coulomb?upload(dev,rho):nullptr;
    // Keep as many auxiliary rows resident as fit. Only a single small block
    // needs host staging, even when the entire occupied tensor fits on device.
    const size_t free_bytes=ar.capacity()-ar.used();
    const size_t row_bytes=(oo+block)*sizeof(double);
    const size_t room=free_bytes>512?(free_bytes-512)/row_bytes:0;
    const int panel=room>=size_t(na)?na:std::max<size_t>(1,room/block)*block;
    auto *right=ar.alloc<double>(panel*oo),*dots=ar.alloc<double>(i64(panel)*block);
    std::vector<double> hb(block*oo);
    auto load_rows=[&](int first,int rows,double* dst){
      row_io(hs.get(),i64(first)*oo,hb.data(),rows*oo,false);
      dev.upload(dst,hb.data(),rows*oo*sizeof(double));
    };
    for(int b=0;b<na;b+=panel){
      const int rows=std::min(panel,na-b);
      for(int offset=0;offset<rows;offset+=block)
        load_rows(b+offset,std::min(block,rows-offset),right+offset*oo);
      for(int a=b;a<na;a+=block){
        const int m=std::min(block,na-a),l=std::min(rows,a+m-b);
        const double* columns=right;
        if(a-b<rows)columns=right+(a-b)*oo;
        else{load_rows(a,m,left);columns=left;}
        product(dev,true,false,l,m,oo,exchange[ch],right,oo,columns,oo,0.,dots,l);
        if(shared_coulomb)parallel_for(dev,l*m,[=] __device__(i64 i){dots[i]-=.5*charges[b+i%l]*charges[a+i/l];});
        LDFT_CUDA(fit_metric_derivative_tile(dev.stream(),bas.g,bas.ps,host.constant,bas.f,bas.t,
                 aux_atom,a,m,b,l,omega[ch],dots,grad));
      }
    }
    report(ch,"metric derivative");
  }
}
}

