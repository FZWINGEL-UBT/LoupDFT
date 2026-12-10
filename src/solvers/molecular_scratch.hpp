#pragma once
#include "core/error.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

namespace ldft::molecular {
template<class T> inline void row_io(FILE* f,int64_t offset,T* buf,size_t count,bool write){
  const int fd=fileno(f);
  char* p=reinterpret_cast<char*>(buf);
  size_t left=count*sizeof(T);
  off_t pos=off_t(offset)*sizeof(T);
  while(left){
    ssize_t got=write?pwrite(fd,p,left,pos):pread(fd,p,left,pos);
    if(got<0 && errno==EINTR) continue;
    LDFT_REQUIRE(got>0,"fitted-integral scratch I/O failed: "<<(got<0?std::strerror(errno):"unexpected EOF"));
    left-=got;pos+=got;p+=got;
  }
}

template<class T=double> inline void reserve_scratch(FILE* f,int64_t elements){
  const auto bytes=off_t(elements)*sizeof(T);
  int status;
  do{status=fallocate(fileno(f),0,0,bytes);}while(status<0 && errno==EINTR);
  if(status==0)return;
  const int error=errno;
  LDFT_REQUIRE(error==EOPNOTSUPP || error==ENOSYS || error==EINVAL,
               "RI scratch reservation failed: "<<std::strerror(error));
  // Some mounted filesystems lack fallocate. glibc's fallback writes one
  // byte per filesystem block, incurring a round trip for each write.
  std::vector<T> zeros(std::min<int64_t>(elements,1<<20),0.);
  for(int64_t first=0;first<elements;first+=zeros.size())
    row_io(f,first,zeros.data(),std::min<int64_t>(zeros.size(),elements-first),true);
  LDFT_REQUIRE(fdatasync(fileno(f))==0,"RI scratch reservation flush failed: "<<std::strerror(errno));
}

// Convert at the file boundary so all contractions can use their original precision.
inline void factor_read(FILE* file,bool narrow,int64_t offset,double* out,size_t count,
                        std::vector<float>& scratch){
  if(!narrow){row_io(file,offset,out,count,false);return;}
  scratch.resize(count);
  row_io(file,offset,scratch.data(),count,false);
  std::copy_n(scratch.data(),count,out);
}

// Collect adjacent GPU tiles so each system call writes a wider part of a
// factor row. The on-disk row order is also the SCF reader's iteration order.
template<class T=double> class FactorWriter {
  FILE* file_;
  int rows_,columns_,width_,start_=0,used_=0;
  std::vector<T> panel_;
public:
  FactorWriter(FILE* file,int rows,int columns,int tile):file_(file),rows_(rows),columns_(columns){
    const size_t tiles=std::clamp<size_t>((256ULL<<20)/(sizeof(T)*rows*tile),1,32);
    width_=std::min<size_t>(columns,tile*tiles);
    if(width_>tile)panel_.resize(size_t(rows)*width_);
  }
  void append(int first,int count,T* data){
    LDFT_REQUIRE(first==start_+used_ && count>0 && used_+count<=width_ && first+count<=columns_,
                 "noncontiguous RI factor panel");
    if(panel_.empty()){
      for(int r=0;r<rows_;++r)
        row_io(file_,int64_t(r)*columns_+first,data+size_t(r)*count,count,true);
      start_+=count;
      return;
    }
    for(int r=0;r<rows_;++r)
      std::copy_n(data+size_t(r)*count,count,panel_.data()+size_t(r)*width_+used_);
    used_+=count;
    if(used_!=width_ && first+count!=columns_)return;
    if(used_==columns_)row_io(file_,0,panel_.data(),panel_.size(),true);
    else for(int r=0;r<rows_;++r)
      row_io(file_,int64_t(r)*columns_+start_,panel_.data()+size_t(r)*width_,used_,true);
    start_+=used_;used_=0;
  }
};
}
