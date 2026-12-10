// Layer 0 (core): scalar and complex types shared by host and device code.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LDFT_HD __host__ __device__
#else
#define LDFT_HD
#endif

namespace ldft {

using i32 = std::int32_t;
using i64 = std::int64_t;

// Complex number with the memory layout of std::complex<T> and cu{Double,}Complex.
// An aggregate on purpose: device buffers of it can be zeroed with memset.
template <class T>
struct Cplx {
  T re, im;
};

using c64 = Cplx<double>;
using c32 = Cplx<float>;

template <class T> LDFT_HD inline Cplx<T> operator+(Cplx<T> a, Cplx<T> b) { return {a.re + b.re, a.im + b.im}; }
template <class T> LDFT_HD inline Cplx<T> operator-(Cplx<T> a, Cplx<T> b) { return {a.re - b.re, a.im - b.im}; }
template <class T> LDFT_HD inline Cplx<T> operator-(Cplx<T> a) { return {-a.re, -a.im}; }
template <class T> LDFT_HD inline Cplx<T> operator*(Cplx<T> a, Cplx<T> b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
template <class T> LDFT_HD inline Cplx<T> operator*(Cplx<T> a, T s) { return {a.re * s, a.im * s}; }
template <class T> LDFT_HD inline Cplx<T> operator*(T s, Cplx<T> a) { return {a.re * s, a.im * s}; }
template <class T> LDFT_HD inline Cplx<T>& operator+=(Cplx<T>& a, Cplx<T> b) { a.re += b.re; a.im += b.im; return a; }
template <class T> LDFT_HD inline Cplx<T>& operator-=(Cplx<T>& a, Cplx<T> b) { a.re -= b.re; a.im -= b.im; return a; }
template <class T> LDFT_HD inline Cplx<T> conj(Cplx<T> a) { return {a.re, -a.im}; }
template <class T> LDFT_HD inline T norm2(Cplx<T> a) { return a.re * a.re + a.im * a.im; }
// conj(a) * b
template <class T> LDFT_HD inline Cplx<T> conj_mul(Cplx<T> a, Cplx<T> b) {
  return {a.re * b.re + a.im * b.im, a.re * b.im - a.im * b.re};
}

}  // namespace ldft
