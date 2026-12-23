#include "numerics/host_lapack.hpp"

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ldft::host_lapack {
namespace {

using z64 = std::complex<double>;

// Fortran interfaces (gfortran passes the lengths of character arguments last); I is the integer width.
template <class I>
struct Api {
  using syevd_t = void (*)(const char*, const char*, const I*, double*, const I*, double*, double*, const I*, I*,
                           const I*, I*, std::size_t, std::size_t);
  using ssyevd_t = void (*)(const char*, const char*, const I*, float*, const I*, float*, float*, const I*, I*,
                            const I*, I*, std::size_t, std::size_t);
  using heevd_t = void (*)(const char*, const char*, const I*, z64*, const I*, double*, z64*, const I*, double*,
                           const I*, I*, const I*, I*, std::size_t, std::size_t);
  using dpotrf_t = void (*)(const char*, const I*, double*, const I*, I*, std::size_t);
  using dpstrf_t = void (*)(const char*, const I*, double*, const I*, I*, I*, const double*, double*, I*, std::size_t);
  using zpotrf_t = void (*)(const char*, const I*, z64*, const I*, I*, std::size_t);
  using dtrtri_t = void (*)(const char*, const char*, const I*, double*, const I*, I*, std::size_t, std::size_t);
  using ztrtri_t = void (*)(const char*, const char*, const I*, z64*, const I*, I*, std::size_t, std::size_t);
  using dgeqrf_t = void (*)(const I*, const I*, double*, const I*, double*, double*, const I*, I*);
  using dorgqr_t = void (*)(const I*, const I*, const I*, double*, const I*, const double*, double*, const I*, I*);
  using zgeqrf_t = void (*)(const I*, const I*, z64*, const I*, z64*, z64*, const I*, I*);
  syevd_t dsyevd = nullptr;
  ssyevd_t ssyevd = nullptr;  // optional FP32 symmetric eigensolver
  heevd_t zheevd = nullptr;
  dpotrf_t dpotrf = nullptr;
  dpstrf_t dpstrf = nullptr;  // optional complete-pivoted PSD Cholesky (Higham, 1990; Lucas, LAPACK WN 161)
  zpotrf_t zpotrf = nullptr;
  dtrtri_t dtrtri = nullptr;
  ztrtri_t ztrtri = nullptr;
  dgeqrf_t dgeqrf = nullptr;  // optional (geqrf has a portable fallback)
  dorgqr_t dorgqr = nullptr;  // optional explicit Q factor for thin QR
  zgeqrf_t zgeqrf = nullptr;
  bool complete() const { return dsyevd && zheevd && dpotrf && zpotrf && dtrtri && ztrtri; }
};

struct State {
  std::mutex lock;
  std::string requested;  // "" automatic, "none", or a path
  bool resolved = false;
  void* handle = nullptr;
  std::string path;
  bool ilp64 = false;
  Api<int32_t> lp;
  Api<int64_t> ilp;
  int (*threads_local)(int) = nullptr;  // OpenBLAS / MKL: set this thread's count, return the previous one
  void (*threads_set)(int) = nullptr;
  int (*threads_get)() = nullptr;
  int max_order = 192;
  int max_batch = 8;
  int threads = 1;      // BLAS threads for a matrix of at least kThreadOrder rows
};

State& state() {
  static State s;
  return s;
}

void* symbol(void* h, const std::string& name) { return dlsym(h, name.c_str()); }

template <class I>
bool bind(void* h, Api<I>& api, const std::vector<std::pair<std::string, std::string>>& affixes) {
  for (const auto& [pre, post] : affixes) {
    api.dsyevd = reinterpret_cast<typename Api<I>::syevd_t>(symbol(h, pre + "dsyevd" + post));
    api.zheevd = reinterpret_cast<typename Api<I>::heevd_t>(symbol(h, pre + "zheevd" + post));
    api.dpotrf = reinterpret_cast<typename Api<I>::dpotrf_t>(symbol(h, pre + "dpotrf" + post));
    api.zpotrf = reinterpret_cast<typename Api<I>::zpotrf_t>(symbol(h, pre + "zpotrf" + post));
    api.dtrtri = reinterpret_cast<typename Api<I>::dtrtri_t>(symbol(h, pre + "dtrtri" + post));
    api.ztrtri = reinterpret_cast<typename Api<I>::ztrtri_t>(symbol(h, pre + "ztrtri" + post));
    if (api.complete()) {
      api.ssyevd = reinterpret_cast<typename Api<I>::ssyevd_t>(symbol(h, pre + "ssyevd" + post));
      api.dpstrf = reinterpret_cast<typename Api<I>::dpstrf_t>(symbol(h, pre + "dpstrf" + post));
      api.dgeqrf = reinterpret_cast<typename Api<I>::dgeqrf_t>(symbol(h, pre + "dgeqrf" + post));
      api.dorgqr = reinterpret_cast<typename Api<I>::dorgqr_t>(symbol(h, pre + "dorgqr" + post));
      api.zgeqrf = reinterpret_cast<typename Api<I>::zgeqrf_t>(symbol(h, pre + "zgeqrf" + post));
      return true;
    }
  }
  api = Api<I>{};
  return false;
}

bool open_library(State& s, const std::string& path) {
  void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) return false;
  if (bind(h, s.lp, {{"", "_"}, {"scipy_", "_"}})) s.ilp64 = false;
  else if (bind(h, s.ilp, {{"scipy_", "_64_"}, {"", "_64_"}, {"", "_64"}})) s.ilp64 = true;
  else {
    dlclose(h);
    return false;
  }
  s.handle = h;
  s.path = path;
  s.threads_local = reinterpret_cast<int (*)(int)>(symbol(h, "openblas_set_num_threads_local"));
  if (!s.threads_local) s.threads_local = reinterpret_cast<int (*)(int)>(symbol(h, "MKL_Set_Num_Threads_Local"));
  if (!s.threads_local)
    for (const char* pre : {"openblas", "scipy_openblas"})
      for (const char* post : {"", "64_"}) {
        auto* set = symbol(h, std::string(pre) + "_set_num_threads" + post);
        auto* get = symbol(h, std::string(pre) + "_get_num_threads" + post);
        if (set && get && !s.threads_set) {
          s.threads_set = reinterpret_cast<void (*)(int)>(set);
          s.threads_get = reinterpret_cast<int (*)()>(get);
        }
      }
  return true;
}

void resolve(State& s) {
  if (s.resolved) return;
  s.resolved = true;
  if (s.requested == "none") return;
  if (!s.requested.empty()) {
    open_library(s, s.requested);
    return;
  }
  if (const char* env = std::getenv("LOUPDFT_LAPACK"); env && *env) {
    if (std::string(env) != "none") open_library(s, env);
    return;
  }
  for (const char* name : {"libopenblas.so.0", "libopenblas.so", "libflexiblas.so.3", "liblapack.so.3",
                           "libmkl_rt.so.2", "libmkl_rt.so"})
    if (open_library(s, name)) return;
}

State& ready() {
  State& s = state();
  std::lock_guard<std::mutex> g(s.lock);
  resolve(s);
  return s;
}

constexpr int kThreadOrder = 128;

// The BLAS threads of one call: one below kThreadOrder rows (a small matrix gains nothing from waking the
// pool), else State::threads. The library's own setting is restored afterwards.
struct Threads {
  State& s;
  int previous = -1, want = 1;
  Threads(State& st, int n) : s(st), want(n >= kThreadOrder ? std::max(1, st.threads) : 1) {
    if (s.threads_local) previous = s.threads_local(want);
    else if (s.threads_set) {
      previous = s.threads_get();
      if (previous != want) s.threads_set(want);
    }
  }
  ~Threads() {
    if (previous < 1) return;
    if (s.threads_local) s.threads_local(previous);
    else if (s.threads_set && previous != want) s.threads_set(previous);
  }
};

template <class I>
int run_syevd(const Api<I>& api, int n, double* a, double* w) {
  const I nn = n, lwork = 1 + 6 * static_cast<I>(n) + 2 * static_cast<I>(n) * n, liwork = 3 + 5 * static_cast<I>(n);
  I info = 0;
  if (n <= 2048) {
    thread_local std::vector<double> work;
    thread_local std::vector<I> iwork;
    work.resize(lwork);
    iwork.resize(liwork);
    api.dsyevd("V", "U", &nn, a, &nn, w, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
  } else {
    // Release large (>64 MiB/thread) scratch immediately after big eigensolves to avoid pinning RSS.
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<I> iwork(static_cast<std::size_t>(liwork));
    api.dsyevd("V", "U", &nn, a, &nn, w, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
  }
  return static_cast<int>(info);
}

template <class I>
int run_syevd_seq_batch(const Api<I>& api, int n, int batch, double* a, std::int64_t stride_a, double* w,
                        std::int64_t stride_w) {
  const I nn = n, lwork = 1 + 6 * static_cast<I>(n) + 2 * static_cast<I>(n) * n, liwork = 3 + 5 * static_cast<I>(n);
  std::vector<double> work(static_cast<std::size_t>(lwork));
  std::vector<I> iwork(static_cast<std::size_t>(liwork));
  int first_err = 0;
  for (int b = 0; b < batch; ++b) {
    I info = 0;
    api.dsyevd("V", "U", &nn, a + b * stride_a, &nn, w + b * stride_w, work.data(), &lwork, iwork.data(), &liwork,
               &info, 1, 1);
    if (info != 0 && first_err == 0) first_err = static_cast<int>(info);
  }
  return first_err;
}

template <class I>
int run_ssyevd(const Api<I>& api, int n, float* a, float* w, bool need_vecs = true) {
  const char* jobz = need_vecs ? "V" : "N";
  const I nn = n;
  const I lwork = need_vecs ? (1 + 6 * static_cast<I>(n) + 2 * static_cast<I>(n) * n) : (1 + 2 * static_cast<I>(n));
  const I liwork = need_vecs ? (3 + 5 * static_cast<I>(n)) : 1;
  I info = 0;
  if (!need_vecs || n <= 2048) {
    thread_local std::vector<float> work;
    thread_local std::vector<I> iwork;
    work.resize(static_cast<std::size_t>(lwork));
    iwork.resize(static_cast<std::size_t>(liwork));
    api.ssyevd(jobz, "U", &nn, a, &nn, w, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
  } else {
    std::vector<float> work(static_cast<std::size_t>(lwork));
    std::vector<I> iwork(static_cast<std::size_t>(liwork));
    api.ssyevd(jobz, "U", &nn, a, &nn, w, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
  }
  return static_cast<int>(info);
}

template <class I>
int run_ssyevd_seq_batch(const Api<I>& api, int n, int batch, float* a, std::int64_t stride_a, float* w,
                         std::int64_t stride_w, bool need_vecs = true) {
  const char* jobz = need_vecs ? "V" : "N";
  const I nn = n;
  const I lwork = need_vecs ? (1 + 6 * static_cast<I>(n) + 2 * static_cast<I>(n) * n) : (1 + 2 * static_cast<I>(n));
  const I liwork = need_vecs ? (3 + 5 * static_cast<I>(n)) : 1;
  std::vector<float> work(static_cast<std::size_t>(lwork));
  std::vector<I> iwork(static_cast<std::size_t>(liwork));
  int first_err = 0;
  for (int b = 0; b < batch; ++b) {
    I info = 0;
    api.ssyevd(jobz, "U", &nn, a + b * stride_a, &nn, w + b * stride_w, work.data(), &lwork, iwork.data(), &liwork,
               &info, 1, 1);
    if (info != 0 && first_err == 0) first_err = static_cast<int>(info);
  }
  return first_err;
}

template <class I>
int run_heevd(const Api<I>& api, int n, z64* a, double* w) {
  const I nn = n, lwork = 2 * static_cast<I>(n) + static_cast<I>(n) * n;
  const I lrwork = 1 + 5 * static_cast<I>(n) + 2 * static_cast<I>(n) * n, liwork = 3 + 5 * static_cast<I>(n);
  thread_local std::vector<z64> work;
  thread_local std::vector<double> rwork;
  thread_local std::vector<I> iwork;
  work.resize(lwork);
  rwork.resize(lrwork);
  iwork.resize(liwork);
  I info = 0;
  api.zheevd("V", "U", &nn, a, &nn, w, work.data(), &lwork, rwork.data(), &lrwork, iwork.data(), &liwork, &info, 1, 1);
  return static_cast<int>(info);
}

template <class I, class T, class Potrf, class Trtri>
int run_potrf_inverse(Potrf potrf, Trtri trtri, int n, T* a, T* inv) {
  const I nn = n;
  I info = 0;
  potrf("U", &nn, a, &nn, &info, 1);
  if (info != 0) return static_cast<int>(info);
  const std::size_t m = static_cast<std::size_t>(n);
  for (std::size_t j = 0; j < m; ++j)
    for (std::size_t i = 0; i < m; ++i) inv[j * m + i] = i <= j ? a[j * m + i] : T(0);
  trtri("U", "N", &nn, inv, &nn, &info, 1, 1);
  return static_cast<int>(info);
}

// LAPACK's geqrf (workspace query, then the factorisation); R in the upper triangle of a.
template <class I, class T, class Geqrf>
int run_geqrf(Geqrf geqrf, int m, int n, T* a, int lda) {
  const I mm = m, nn = n, ld = lda;
  I info = 0, query = -1;
  T size(0);
  std::vector<T> tau(std::max(1, n));
  geqrf(&mm, &nn, a, &ld, tau.data(), &size, &query, &info);
  if (info != 0) return static_cast<int>(info);
  const I lwork = std::max<I>(1, static_cast<I>(std::real(size)));
  std::vector<T> work(lwork);
  geqrf(&mm, &nn, a, &ld, tau.data(), work.data(), &lwork, &info);
  return static_cast<int>(info);
}

inline double cj(double v) { return v; }
inline z64 cj(z64 v) { return std::conj(v); }

// Householder QR without a library: reflectors P = 1 - 2 u u^H / |u|^2 with u = x - beta e1,
// beta = -exp(i arg x0) |x|, so that P x = beta e1 (R's diagonal carries the column norms with phases).
template <class T>
int portable_geqrf(int m, int n, T* a, int lda) {
  std::vector<T> u(m);
  for (int k = 0; k < n; ++k) {
    T* col = a + static_cast<std::size_t>(k) * lda;
    double xn2 = 0.0;
    for (int i = k; i < m; ++i) xn2 += std::norm(col[i]);
    const double xn = std::sqrt(xn2);
    if (xn == 0.0) continue;
    const double a0 = std::abs(col[k]);
    const T phase = a0 > 0.0 ? col[k] / a0 : T(1);
    const T beta = -phase * xn;
    for (int i = k; i < m; ++i) u[i] = col[i];
    u[k] -= beta;
    const double un2 = 2.0 * (xn2 + xn * a0);  // |u|^2
    for (int j = k + 1; j < n; ++j) {
      T* cj_col = a + static_cast<std::size_t>(j) * lda;
      T d(0);
      for (int i = k; i < m; ++i) d += cj(u[i]) * cj_col[i];
      const T f = T(2.0 / un2) * d;
      for (int i = k; i < m; ++i) cj_col[i] -= f * u[i];
    }
    col[k] = beta;
    for (int i = k + 1; i < m; ++i) col[i] = T(0);
  }
  return 0;
}

}  // namespace

void set_library(const std::string& path) {
  State& s = state();
  std::lock_guard<std::mutex> g(s.lock);
  if (s.resolved && path == s.requested) return;
  // a library once opened stays mapped (its symbols may still be referenced by a caller); only the choice changes
  s.requested = path;
  s.resolved = false;
  s.handle = nullptr;
  s.path.clear();
  s.lp = Api<int32_t>{};
  s.ilp = Api<int64_t>{};
  s.threads_local = nullptr;
  s.threads_set = nullptr;
  s.threads_get = nullptr;
}

std::string library() { return ready().path; }
bool available() { return ready().handle != nullptr; }

bool can_overlap() {
#if defined(_OPENMP)
  if (omp_in_parallel() || omp_get_max_threads() != 1) return false;
#endif
  const State& s = ready();
  return s.threads_local && s.threads == 1;
}

void set_max_order(int n) { state().max_order = n < 0 ? 0 : n; }
int max_order() { return state().max_order; }
void set_max_batch(int b) { state().max_batch = b < 1 ? 1 : b; }
void set_threads(int t) { state().threads = t < 1 ? 1 : t; }

bool use(int n, int batch) {
  State& s = state();
  if (n <= 0 || batch <= 0 || n > s.max_order || batch > s.max_batch) return false;
  return ready().handle != nullptr;
}

int syevd(int n, double* a, double* w) {
  State& s = ready();
  Threads one(s, n);
  return s.ilp64 ? run_syevd(s.ilp, n, a, w) : run_syevd(s.lp, n, a, w);
}

int heevd(int n, z64* a, double* w) {
  State& s = ready();
  Threads one(s, n);
  return s.ilp64 ? run_heevd(s.ilp, n, a, w) : run_heevd(s.lp, n, a, w);
}

int syevd_batch(int n, int batch, double* a, std::int64_t stride_a, double* w, std::int64_t stride_w) {
  if (n <= 0 || batch <= 0) return 0;
  State& s = ready();
  if (!s.handle) return -1;
  // For large matrices (n >= 1536, workspace >= ~36 MiB/matrix) with modest batch size (<= 8),
  // sequential execution with up to 16 BLAS threads avoids L3/DRAM thrashing (~3x faster on Xeon
  // than batch x 1-thread OpenMP and 4-8x lower host scratch RSS).
  if (batch == 1 || (n >= 1536 && batch <= 8)) {
    int want = s.threads;
#if defined(_OPENMP)
    if (n >= 256) want = std::max(want, std::min(16, omp_get_max_threads()));
#endif
    int prev = -1;
    if (s.threads_local) prev = s.threads_local(want);
    else if (s.threads_set) {
      prev = s.threads_get();
      if (prev != want) s.threads_set(want);
    }
    const int first_err = s.ilp64 ? run_syevd_seq_batch(s.ilp, n, batch, a, stride_a, w, stride_w)
                                  : run_syevd_seq_batch(s.lp, n, batch, a, stride_a, w, stride_w);
    if (prev >= 1) {
      if (s.threads_local) s.threads_local(prev);
      else if (s.threads_set && prev != want) s.threads_set(prev);
    }
    return first_err;
  }
  static std::mutex batch_mu;
  std::lock_guard<std::mutex> batch_guard(batch_mu);
  // Set process/global BLAS threads to 1 once outside the OpenMP loop to avoid contention and data races.
  int prev_global = -1;
  if (!s.threads_local && s.threads_set) {
    prev_global = s.threads_get();
    if (prev_global != 1) s.threads_set(1);
  }
  int per_task = 1;
#if defined(_OPENMP)
  if (s.threads_local && n >= 256) {
    const int max_t = std::min(16, std::max(1, omp_get_max_threads()));
    per_task = std::max(1, max_t / std::min(batch, max_t));
  }
#endif
  std::atomic<int> first_err{0};
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
  for (int b = 0; b < batch; ++b) {
    int prev_loc = -1;
    if (s.threads_local) prev_loc = s.threads_local(per_task);
    const int info = s.ilp64 ? run_syevd(s.ilp, n, a + b * stride_a, w + b * stride_w)
                             : run_syevd(s.lp, n, a + b * stride_a, w + b * stride_w);
    if (prev_loc >= 1 && s.threads_local) s.threads_local(prev_loc);
    if (info != 0) {
      int exp = 0;
      first_err.compare_exchange_strong(exp, info);
    }
  }
  if (!s.threads_local && s.threads_set && prev_global >= 1 && prev_global != 1) s.threads_set(prev_global);
  return first_err.load();
}

int ssyevd_batch(int n, int batch, float* a, std::int64_t stride_a, float* w, std::int64_t stride_w,
                 bool need_vecs) {
  if (n <= 0 || batch <= 0) return 0;
  State& s = ready();
  if (!s.handle) return -1;
  if (s.ilp64 ? !s.ilp.ssyevd : !s.lp.ssyevd) return -1;
  // For eigenvalues-only (!need_vecs), scratch is O(n) (~20 KB), so parallel OpenMP across all
  // batch > 1 matrices scales cleanly across 32-64 CPU cores with zero RAM blowup.
  if (batch == 1 || (need_vecs && n >= 1536 && batch <= 8)) {
    int want = s.threads;
#if defined(_OPENMP)
    if (n >= 256) want = std::max(want, std::min(32, omp_get_max_threads()));
#endif
    int prev = -1;
    if (s.threads_local) prev = s.threads_local(want);
    else if (s.threads_set) {
      prev = s.threads_get();
      if (prev != want) s.threads_set(want);
    }
    const int first_err = s.ilp64 ? run_ssyevd_seq_batch(s.ilp, n, batch, a, stride_a, w, stride_w, need_vecs)
                                  : run_ssyevd_seq_batch(s.lp, n, batch, a, stride_a, w, stride_w, need_vecs);
    if (prev >= 1) {
      if (s.threads_local) s.threads_local(prev);
      else if (s.threads_set && prev != want) s.threads_set(prev);
    }
    return first_err;
  }
  static std::mutex batch_mu;
  std::lock_guard<std::mutex> batch_guard(batch_mu);
  int prev_global = -1;
  if (!s.threads_local && s.threads_set) {
    prev_global = s.threads_get();
    if (prev_global != 1) s.threads_set(1);
  }
  int per_task = 1;
#if defined(_OPENMP)
  if (s.threads_local && n >= 256) {
    const int max_t = std::min(need_vecs ? 16 : 32, std::max(1, omp_get_max_threads()));
    per_task = std::max(1, max_t / std::min(batch, max_t));
  }
#endif
  std::atomic<int> first_err{0};
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
  for (int b = 0; b < batch; ++b) {
    int prev_loc = -1;
    if (s.threads_local) prev_loc = s.threads_local(per_task);
    const int info = s.ilp64 ? run_ssyevd(s.ilp, n, a + b * stride_a, w + b * stride_w, need_vecs)
                             : run_ssyevd(s.lp, n, a + b * stride_a, w + b * stride_w, need_vecs);
    if (prev_loc >= 1 && s.threads_local) s.threads_local(prev_loc);
    if (info != 0) {
      int exp = 0;
      first_err.compare_exchange_strong(exp, info);
    }
  }
  if (!s.threads_local && s.threads_set && prev_global >= 1 && prev_global != 1) s.threads_set(prev_global);
  return first_err.load();
}

int heevd_batch(int n, int batch, z64* a, std::int64_t stride_a, double* w, std::int64_t stride_w) {
  if (n <= 0 || batch <= 0) return 0;
  State& s = ready();
  if (!s.handle) return -1;
  if (batch == 1 || (n >= 1536 && batch <= 8)) {
    int want = s.threads;
#if defined(_OPENMP)
    if (n >= 256) want = std::max(want, std::min(16, omp_get_max_threads()));
#endif
    int prev = -1;
    if (s.threads_local) prev = s.threads_local(want);
    else if (s.threads_set) {
      prev = s.threads_get();
      if (prev != want) s.threads_set(want);
    }
    int first_err = 0;
    for (int b = 0; b < batch; ++b) {
      const int info = s.ilp64 ? run_heevd(s.ilp, n, a + b * stride_a, w + b * stride_w)
                               : run_heevd(s.lp, n, a + b * stride_a, w + b * stride_w);
      if (info != 0 && first_err == 0) first_err = info;
    }
    if (prev >= 1) {
      if (s.threads_local) s.threads_local(prev);
      else if (s.threads_set && prev != want) s.threads_set(prev);
    }
    return first_err;
  }
  static std::mutex batch_mu;
  std::lock_guard<std::mutex> batch_guard(batch_mu);
  int prev_global = -1;
  if (!s.threads_local && s.threads_set) {
    prev_global = s.threads_get();
    if (prev_global != 1) s.threads_set(1);
  }
  std::atomic<int> first_err{0};
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
  for (int b = 0; b < batch; ++b) {
    int prev_loc = -1;
    if (s.threads_local) prev_loc = s.threads_local(1);
    const int info = s.ilp64 ? run_heevd(s.ilp, n, a + b * stride_a, w + b * stride_w)
                             : run_heevd(s.lp, n, a + b * stride_a, w + b * stride_w);
    if (prev_loc >= 1 && s.threads_local) s.threads_local(prev_loc);
    if (info != 0) {
      int exp = 0;
      first_err.compare_exchange_strong(exp, info);
    }
  }
  if (!s.threads_local && s.threads_set && prev_global >= 1 && prev_global != 1) s.threads_set(prev_global);
  return first_err.load();
}

int potrf(int n, z64* a) {
  State& s = ready();
  Threads one(s, n);
  if (s.ilp64) {
    const int64_t nn = n;
    int64_t info = 0;
    s.ilp.zpotrf("U", &nn, a, &nn, &info, 1);
    return static_cast<int>(info);
  }
  const int32_t nn = n;
  int32_t info = 0;
  s.lp.zpotrf("U", &nn, a, &nn, &info, 1);
  return static_cast<int>(info);
}

int potrf_upper(int n, double* a) {
  if (n <= 0) return 0;
  State& s = ready();
  if (!s.handle) return -1;
  int want = s.threads;
#if defined(_OPENMP)
  if (n >= 256) want = std::max(want, std::min(16, omp_get_max_threads()));
#endif
  int prev = -1;
  if (s.threads_local) prev = s.threads_local(want);
  else if (s.threads_set) {
    prev = s.threads_get();
    if (prev != want) s.threads_set(want);
  }
  int rc = 0;
  if (s.ilp64) {
    const int64_t nn = n;
    int64_t info = 0;
    s.ilp.dpotrf("U", &nn, a, &nn, &info, 1);
    rc = static_cast<int>(info);
  } else {
    const int32_t nn = n;
    int32_t info = 0;
    s.lp.dpotrf("U", &nn, a, &nn, &info, 1);
    rc = static_cast<int>(info);
  }
  if (prev >= 1) {
    if (s.threads_local) s.threads_local(prev);
    else if (s.threads_set && prev != want) s.threads_set(prev);
  }
  return rc;
}

bool has_pstrf() {
  State& s = ready();
  if (!s.handle) return false;
  return s.ilp64 ? (s.ilp.dpstrf != nullptr) : (s.lp.dpstrf != nullptr);
}

int pstrf_lower(int n, double* a, int* piv_out, int& rank, double tol) {
  rank = 0;
  if (n <= 0) return 0;
  State& s = ready();
  if (!s.handle) return -1;
  if (s.ilp64 ? !s.ilp.dpstrf : !s.lp.dpstrf) return -1;
  int want = s.threads;
#if defined(_OPENMP)
  if (n >= 256) want = std::max(want, std::min(16, omp_get_max_threads()));
#endif
  int prev = -1;
  if (s.threads_local) prev = s.threads_local(want);
  else if (s.threads_set) {
    prev = s.threads_get();
    if (prev != want) s.threads_set(want);
  }
  std::vector<double> work(static_cast<std::size_t>(2) * static_cast<std::size_t>(n));
  int rc = 0;
  if (s.ilp64) {
    const int64_t nn = n;
    int64_t r64 = 0, info = 0;
    std::vector<int64_t> piv(static_cast<std::size_t>(n));
    s.ilp.dpstrf("L", &nn, a, &nn, piv.data(), &r64, &tol, work.data(), &info, 1);
    rank = static_cast<int>(r64);
    rc = static_cast<int>(info);
    if (rc >= 0 && piv_out) {
      for (int i = 0; i < n; ++i) piv_out[i] = static_cast<int>(piv[static_cast<std::size_t>(i)]) - 1;
    }
  } else {
    const int32_t nn = n;
    int32_t r32 = 0, info = 0;
    std::vector<int32_t> piv(static_cast<std::size_t>(n));
    s.lp.dpstrf("L", &nn, a, &nn, piv.data(), &r32, &tol, work.data(), &info, 1);
    rank = static_cast<int>(r32);
    rc = static_cast<int>(info);
    if (rc >= 0 && piv_out) {
      for (int i = 0; i < n; ++i) piv_out[i] = static_cast<int>(piv[static_cast<std::size_t>(i)]) - 1;
    }
  }
  if (prev >= 1) {
    if (s.threads_local) s.threads_local(prev);
    else if (s.threads_set && prev != want) s.threads_set(prev);
  }
  return rc;
}

bool has_thin_qr() {
  State& s = ready();
  if (!s.handle) return false;
  return s.ilp64 ? (s.ilp.dgeqrf != nullptr && s.ilp.dorgqr != nullptr)
                 : (s.lp.dgeqrf != nullptr && s.lp.dorgqr != nullptr);
}

template <class I>
int run_thin_qr(const Api<I>& api, int m, int n, double* a, double* r_out) {
  const I mm = m, nn = n, lda = m;
  I info = 0, lwork = -1;
  double wq1 = 0.0, wq2 = 0.0;
  std::vector<double> tau(static_cast<std::size_t>(n));
  api.dgeqrf(&mm, &nn, a, &lda, tau.data(), &wq1, &lwork, &info);
  if (info != 0) return static_cast<int>(info);
  api.dorgqr(&mm, &nn, &nn, a, &lda, tau.data(), &wq2, &lwork, &info);
  if (info != 0) return static_cast<int>(info);
  const I lw = std::max<I>(static_cast<I>(std::max(wq1, wq2)) + 1, std::max<I>(1, nn));
  std::vector<double> work(static_cast<std::size_t>(lw));
  api.dgeqrf(&mm, &nn, a, &lda, tau.data(), work.data(), &lw, &info);
  if (info != 0) return static_cast<int>(info);
  if (r_out) {
    const std::size_t m64 = static_cast<std::size_t>(m);
    const std::size_t n64 = static_cast<std::size_t>(n);
    for (std::size_t col = 0; col < n64; ++col) {
      for (std::size_t row = 0; row < n64; ++row) {
        r_out[row + col * n64] = (row <= col) ? a[row + col * m64] : 0.0;
      }
    }
  }
  api.dorgqr(&mm, &nn, &nn, a, &lda, tau.data(), work.data(), &lw, &info);
  return static_cast<int>(info);
}

int thin_qr(int m, int n, double* a, double* r_out) {
  if (m <= 0 || n <= 0 || m < n) return (m < n) ? -2 : 0;
  State& s = ready();
  if (!s.handle) return -1;
  if (s.ilp64 ? (!s.ilp.dgeqrf || !s.ilp.dorgqr) : (!s.lp.dgeqrf || !s.lp.dorgqr)) return -1;
  int want = s.threads;
#if defined(_OPENMP)
  if (n >= 128) want = std::max(want, std::min(16, omp_get_max_threads()));
#endif
  int prev = -1;
  if (s.threads_local) prev = s.threads_local(want);
  else if (s.threads_set) {
    prev = s.threads_get();
    if (prev != want) s.threads_set(want);
  }
  const int rc = s.ilp64 ? run_thin_qr<int64_t>(s.ilp, m, n, a, r_out) : run_thin_qr<int32_t>(s.lp, m, n, a, r_out);
  if (prev >= 1) {
    if (s.threads_local) s.threads_local(prev);
    else if (s.threads_set && prev != want) s.threads_set(prev);
  }
  return rc;
}

int potrf_inverse(int n, double* a, double* inv) {
  State& s = ready();
  if (!s.handle) return -1;
  int want = s.threads;
#if defined(_OPENMP)
  if (n >= 256) want = std::max(want, std::min(16, omp_get_max_threads()));
#endif
  int prev = -1;
  if (s.threads_local) prev = s.threads_local(want);
  else if (s.threads_set) {
    prev = s.threads_get();
    if (prev != want) s.threads_set(want);
  }
  const int rc = s.ilp64 ? run_potrf_inverse<int64_t>(s.ilp.dpotrf, s.ilp.dtrtri, n, a, inv)
                         : run_potrf_inverse<int32_t>(s.lp.dpotrf, s.lp.dtrtri, n, a, inv);
  if (prev >= 1) {
    if (s.threads_local) s.threads_local(prev);
    else if (s.threads_set && prev != want) s.threads_set(prev);
  }
  return rc;
}

int potrf_inverse(int n, z64* a, z64* inv) {
  State& s = ready();
  Threads one(s, n);
  return s.ilp64 ? run_potrf_inverse<int64_t>(s.ilp.zpotrf, s.ilp.ztrtri, n, a, inv)
                 : run_potrf_inverse<int32_t>(s.lp.zpotrf, s.lp.ztrtri, n, a, inv);
}

int geqrf(int m, int n, double* a, int lda) {
  State& s = ready();
  if (s.handle && (s.ilp64 ? s.ilp.dgeqrf != nullptr : s.lp.dgeqrf != nullptr)) {
    Threads one(s, n);
    return s.ilp64 ? run_geqrf<int64_t>(s.ilp.dgeqrf, m, n, a, lda) : run_geqrf<int32_t>(s.lp.dgeqrf, m, n, a, lda);
  }
  return portable_geqrf(m, n, a, lda);
}

int geqrf(int m, int n, z64* a, int lda) {
  State& s = ready();
  if (s.handle && (s.ilp64 ? s.ilp.zgeqrf != nullptr : s.lp.zgeqrf != nullptr)) {
    Threads one(s, n);
    return s.ilp64 ? run_geqrf<int64_t>(s.ilp.zgeqrf, m, n, a, lda) : run_geqrf<int32_t>(s.lp.zgeqrf, m, n, a, lda);
  }
  return portable_geqrf(m, n, a, lda);
}

}  // namespace ldft::host_lapack
