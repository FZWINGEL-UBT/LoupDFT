#include "core/comm.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "core/device.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"

namespace ldft {

namespace {

// The few NCCL / RCCL entry points used, declared here so that the build needs neither (the two libraries
// share this C interface; the enumerators are those of nccl.h and rccl.h).
using ncclComm_t = void*;
using nccl_init_all_t = int (*)(ncclComm_t*, int, const int*);
using nccl_all_reduce_t = int (*)(const void*, void*, std::size_t, int, int, ncclComm_t, void*);
using nccl_broadcast_t = int (*)(const void*, void*, std::size_t, int, int, ncclComm_t, void*);
using nccl_all_gather_t = int (*)(const void*, void*, std::size_t, int, ncclComm_t, void*);
using nccl_destroy_t = int (*)(ncclComm_t);
using nccl_status_t = int (*)(ncclComm_t, int*);
using nccl_error_t = const char* (*)(int);
using nccl_group_t = int (*)();
constexpr int kNcclInt8 = 0, kNcclFloat32 = 7, kNcclFloat64 = 8, kNcclSum = 0;

struct NcclLib {
  void* handle = nullptr;
  nccl_init_all_t init_all = nullptr;
  nccl_all_reduce_t all_reduce = nullptr;
  nccl_broadcast_t broadcast = nullptr;
  nccl_all_gather_t all_gather = nullptr;
  nccl_destroy_t destroy = nullptr, abort = nullptr;
  nccl_status_t status = nullptr;
  nccl_error_t error = nullptr;
  nccl_group_t group_start = nullptr, group_end = nullptr;
  std::string name;
};

// Opened once per process; null if the library is not there.
const NcclLib* nccl_lib() {
  static const NcclLib* lib = []() -> const NcclLib* {
#if defined(LDFT_HIP)
    const char* names[] = {"librccl.so.1", "librccl.so"};
    const char* label = "rccl";
#else
    const char* names[] = {"libnccl.so.2", "libnccl.so"};
    const char* label = "nccl";
#endif
    for (const char* n : names) {
      void* h = dlopen(n, RTLD_NOW | RTLD_LOCAL);
      if (!h) continue;
      auto* l = new NcclLib;
      l->handle = h;
      l->init_all = reinterpret_cast<nccl_init_all_t>(dlsym(h, "ncclCommInitAll"));
      l->all_reduce = reinterpret_cast<nccl_all_reduce_t>(dlsym(h, "ncclAllReduce"));
      l->broadcast = reinterpret_cast<nccl_broadcast_t>(dlsym(h, "ncclBroadcast"));
      l->all_gather = reinterpret_cast<nccl_all_gather_t>(dlsym(h, "ncclAllGather"));
      l->abort = reinterpret_cast<nccl_destroy_t>(dlsym(h, "ncclCommAbort"));
      l->destroy = reinterpret_cast<nccl_destroy_t>(dlsym(h, "ncclCommDestroy"));
      l->status = reinterpret_cast<nccl_status_t>(dlsym(h, "ncclCommGetAsyncError"));
      l->error = reinterpret_cast<nccl_error_t>(dlsym(h, "ncclGetErrorString"));
      l->group_start = reinterpret_cast<nccl_group_t>(dlsym(h, "ncclGroupStart"));
      l->group_end = reinterpret_cast<nccl_group_t>(dlsym(h, "ncclGroupEnd"));
      l->name = label;
      if (l->init_all && l->all_reduce && l->broadcast && l->abort && l->destroy && l->status &&
          l->group_start && l->group_end)
        return l;
      delete l;
      dlclose(h);
    }
    return nullptr;
  }();
  return lib;
}

bool nccl_wanted() {
  const char* v = std::getenv("LOUPDFT_NCCL");
  return !(v && std::strcmp(v, "0") == 0);
}

// One issuer for each grouped launch, also across independent systems using overlapping devices.
// Never hold this mutex while waiting for a rank.
std::mutex vendor_mutex;

struct Request {
  void* data;
  std::size_t count;
  int type, root;  // -1: sum, -2: gather
  const std::vector<Comm::Segment>* segments = nullptr;
};

}  // namespace

struct CommGroup {
  explicit CommGroup(int n) : n(n), slot(n, nullptr), slot_n(n, 0), dev(n, nullptr), gpu(n, -1), requests(n) {}
  ~CommGroup() {
    if (!lib) return;
    // Rank threads have stopped. Never live-abort a blocking InitAll communicator from another thread.
    std::lock_guard<std::mutex> lock(vendor_mutex);
    int prev = 0;
    (void)gpuGetDevice(&prev);
    for (int q = 0; q < n; ++q) {
      if (!nccl[q]) continue;
      (void)gpuSetDevice(gpu[q]);
      if (vendor_failed) lib->abort(nccl[q]);
      else lib->destroy(nccl[q]);
    }
    (void)gpuSetDevice(prev);
  }
  const int n;
  std::mutex m;
  std::condition_variable cv;
  long gen = 0;
  int waiting = 0;
  std::atomic<bool> aborted{false};
  std::string why;
  std::vector<const void*> slot;
  std::vector<std::size_t> slot_n;
  std::vector<Device*> dev;
  std::vector<int> gpu;
  // device path, decided at the first device collective
  std::atomic<bool> device_ready{false};
  std::string backend = "none";
  const NcclLib* lib = nullptr;
  std::vector<ncclComm_t> nccl;
  std::vector<Request> requests;
  bool vendor_failed = false;
};

std::vector<std::unique_ptr<Comm>> Comm::group(int n) {
  LDFT_REQUIRE(n >= 1, "a group needs at least one rank");
  auto g = std::make_shared<CommGroup>(n);
  std::vector<std::unique_ptr<Comm>> out;
  for (int r = 0; r < n; ++r) out.emplace_back(new Comm(g, r));
  return out;
}

Comm::~Comm() {
  if (!scratch_) return;
  int prev = 0;
  (void)gpuGetDevice(&prev);
  (void)gpuSetDevice(g_->gpu[rank_]);
  (void)gpuFree(scratch_);
  (void)gpuSetDevice(prev);
}

int Comm::size() const { return g_->n; }

void Comm::attach(Device& dev) {
  dev_ = &dev;
  g_->dev[rank_] = &dev;
  g_->gpu[rank_] = dev.id();
}

void Comm::abort(const std::string& why) noexcept {
  try {
    std::lock_guard<std::mutex> lock(g_->m);
    if (!g_->aborted) {
      g_->aborted = true;
      g_->why = why;
    }
  } catch (...) {
  }
  g_->cv.notify_all();
}

bool Comm::aborted() const { return g_->aborted.load(std::memory_order_relaxed); }

std::string Comm::backend() const {
  std::lock_guard<std::mutex> lock(g_->m);
  return g_->backend;
}

void Comm::barrier() {
  CommGroup& g = *g_;
  if (g.n == 1) return;
  std::unique_lock<std::mutex> lock(g.m);
  LDFT_REQUIRE(!g.aborted, "multi-GPU group aborted: " << g.why);
  const long gen = g.gen;
  if (++g.waiting == g.n) {
    g.waiting = 0;
    ++g.gen;
    g.cv.notify_all();
    return;
  }
  g.cv.wait(lock, [&] { return g.gen != gen || g.aborted; });
  LDFT_REQUIRE(!g.aborted, "multi-GPU group aborted: " << g.why);
}

namespace {

template <class T>
void reduce_slots(CommGroup& g, T* out, std::size_t n, Comm::Op op) {
  for (int q = 0; q < g.n; ++q) {
    LDFT_REQUIRE(g.slot_n[q] == n, "collective sizes differ between ranks: " << g.slot_n[q] << " and " << n);
    const T* s = static_cast<const T*>(g.slot[q]);
    for (std::size_t i = 0; i < n; ++i) {
      if (q == 0) out[i] = s[i];
      else if (op == Comm::Op::Sum) out[i] += s[i];
      else if (op == Comm::Op::Max) out[i] = std::max(out[i], s[i]);
      else out[i] = std::min(out[i], s[i]);
    }
  }
}

}  // namespace

void Comm::allreduce(double* v, std::size_t n, Op op) {
  if (g_->n == 1) return;
  g_->slot[rank_] = v;
  g_->slot_n[rank_] = n;
  barrier();
  std::vector<double> tmp(n);  // every rank reads every slot before any writes its own
  reduce_slots(*g_, tmp.data(), n, op);
  barrier();
  std::copy(tmp.begin(), tmp.end(), v);
}

void Comm::allreduce(i64* v, std::size_t n, Op op) {
  if (g_->n == 1) return;
  g_->slot[rank_] = v;
  g_->slot_n[rank_] = n;
  barrier();
  std::vector<i64> tmp(n);
  reduce_slots(*g_, tmp.data(), n, op);
  barrier();
  std::copy(tmp.begin(), tmp.end(), v);
}

void Comm::broadcast(void* v, std::size_t bytes, int root) {
  if (g_->n == 1) return;
  g_->slot[rank_] = v;
  g_->slot_n[rank_] = bytes;
  barrier();
  if (rank_ != root) {
    LDFT_REQUIRE(g_->slot_n[root] == bytes, "broadcast sizes differ between ranks");
    std::memcpy(v, g_->slot[root], bytes);
  }
  barrier();
}

void Comm::broadcast(std::vector<double>& v, int root) {
  if (g_->n == 1) return;
  g_->slot[rank_] = v.data();
  g_->slot_n[rank_] = v.size();
  barrier();
  if (rank_ != root) {
    const double* s = static_cast<const double*>(g_->slot[root]);
    v.assign(s, s + g_->slot_n[root]);
  }
  barrier();
}

std::vector<double> Comm::allgather(const std::vector<double>& v) {
  if (g_->n == 1) return v;
  g_->slot[rank_] = v.data();
  g_->slot_n[rank_] = v.size();
  barrier();
  std::vector<double> out;
  for (int q = 0; q < g_->n; ++q) {
    const double* s = static_cast<const double*>(g_->slot[q]);
    out.insert(out.end(), s, s + g_->slot_n[q]);
  }
  barrier();
  return out;
}

// ---------------------------------------------------------------------------------------------- devices

void Comm::setup_device() {
  CommGroup& g = *g_;
  if (g.n == 1 || g.device_ready.load(std::memory_order_acquire)) return;
  LDFT_REQUIRE(dev_, "Comm::attach before a device collective");
  barrier();  // every rank attached
  if (rank_ == 0) {
    std::vector<int> ids = g.gpu;
    std::vector<int> sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    const bool distinct = std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
    const NcclLib* lib = distinct && nccl_wanted() ? nccl_lib() : nullptr;
    const char* required = std::getenv("LOUPDFT_NCCL");
    const bool strict = required && std::strcmp(required, "1") == 0;
    LDFT_REQUIRE(!strict || lib, "LOUPDFT_NCCL=1 requires distinct GPUs and a loadable NCCL/RCCL library");
    std::string backend = "peer";
    if (lib) {
      std::lock_guard<std::mutex> lock(vendor_mutex);
      g.nccl.assign(g.n, nullptr);
      g.lib = lib;
      g.vendor_failed = true;
      const int st = lib->init_all(g.nccl.data(), g.n, ids.data());
      LDFT_CUDA(gpuSetDevice(ids[0]));
      LDFT_REQUIRE(st == 0, lib->name << " initialization failed: " << (lib->error ? lib->error(st) : "?"));
      g.vendor_failed = false;
      backend = lib->name;
    }
    std::lock_guard<std::mutex> lock(g.m);
    g.backend = backend;
  }
  barrier();
  if (!g.lib) {
    // peer access to the other GPUs of the group where the hardware has it (copies work without, staged)
    for (int q = 0; q < g.n; ++q) {
      const int other = g.gpu[q];
      if (other == dev_->id()) continue;
      int can = 0;
      if (gpuDeviceCanAccessPeer(&can, dev_->id(), other) == gpuSuccess && can) {
        const gpuError_t e = gpuDeviceEnablePeerAccess(other, 0);
        if (e != gpuSuccess) (void)gpuGetLastError();  // (already enabled by an earlier group)
      }
    }
  }
  barrier();
  if (rank_ == 0) g.device_ready.store(true, std::memory_order_release);
  barrier();
}

double* Comm::scratch(std::size_t n) {
  if (n > scratch_n_) {
    if (scratch_) LDFT_CUDA(gpuFree(scratch_));
    scratch_ = nullptr;
    scratch_n_ = 0;
    LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&scratch_), n * sizeof(double)));
    scratch_n_ = n;
  }
  return scratch_;
}

namespace {

// NCCL User Guide, "Management Of Multiple GPUs From One Thread" and "Fault Tolerance":
// InitAll gives blocking communicators. Rendezvous BEFORE submitting anything, then one host thread
// enqueues all ranks as a group. No caller can sync an unmatched launch if another rank throws.
// No allocation, CUDA calls or exceptions between GroupStart and GroupEnd.
void submit(Comm& c, CommGroup& g, Request req) {
  g.requests[c.rank()] = req;
  c.barrier();
  if (c.rank() == 0) {
    for (const Request& other : g.requests) {
      LDFT_REQUIRE(other.type == req.type && other.count == req.count && other.root == req.root,
                   "multi-GPU collective mismatch");
      if (req.segments) {
        for (std::size_t i = 0; i < req.count; ++i) {
          const auto& a = (*req.segments)[i];
          const auto& b = (*other.segments)[i];
          LDFT_REQUIRE(a.owner == b.owner && a.bytes == b.bytes && a.offset == b.offset,
                       "multi-GPU all-gather layouts differ");
        }
      }
    }
    const auto& lib = *g.lib;
    bool uniform = req.segments && lib.all_gather && req.count % g.n == 0;
    for (std::size_t i = 0; uniform && i < req.count; ++i) {
      const auto& s = (*req.segments)[i];
      const auto& first = (*req.segments)[i - i % g.n];
      uniform = s.owner == static_cast<int>(i % g.n) && s.bytes && s.bytes == first.bytes &&
                s.offset == first.offset + (i % g.n) * first.bytes;
    }
    std::lock_guard<std::mutex> lock(vendor_mutex);
    int st = lib.group_start();
    if (st == 0) {
      for (int q = 0; q < g.n; ++q) {
        auto* p = static_cast<char*>(g.requests[q].data);
        auto stream = g.dev[q]->stream();
        auto comm = g.nccl[q];
        int rc = 0;
        if (!req.segments) {
          rc = req.root == -1 ? lib.all_reduce(p, p, req.count, req.type, kNcclSum, comm, stream)
                              : lib.broadcast(p, p, req.count, req.type, req.root, comm, stream);
        } else {
          for (std::size_t i = 0; i < req.count; i += uniform ? g.n : 1) {
            const auto& s = (*req.segments)[i];
            if (!s.bytes) continue;
            auto* dst = p + s.offset;
            const int err = uniform ? lib.all_gather(dst + q * s.bytes, dst, s.bytes, kNcclInt8, comm, stream)
                                    : lib.broadcast(dst, dst, s.bytes, kNcclInt8, s.owner, comm, stream);
            if (!rc) rc = err;
          }
        }
        if (!st) st = rc;
      }
      const int end = lib.group_end();
      if (!st) st = end;
    }
    for (auto handle : g.nccl) {
      if (st) break;
      int async = 0;
      st = lib.status(handle, &async);
      if (!st) st = async;
    }
    g.vendor_failed = st != 0;
    LDFT_REQUIRE(!st, g.backend << " collective failed: " << (lib.error ? lib.error(st) : "?"));
  }
  c.barrier();  // rank 0 finished using all pointers and enqueued every stream
}

}  // namespace

template <class T>
void Comm::allreduce_device_impl(T* d, i64 n, int nccl_type) {
  CommGroup& g = *g_;
  if (g.n == 1 || n <= 0) return;
  if (!g.device_ready.load(std::memory_order_acquire)) setup_device();
  if (g.lib) {
    submit(*this, g, {d, static_cast<std::size_t>(n), nccl_type, -1});
    return;
  }
  // peer path: rank r sums chunk r over the ranks in rank order, then every rank collects the chunks
  dev_->sync();
  g.slot[rank_] = d;
  g.slot_n[rank_] = static_cast<std::size_t>(n);
  barrier();
  for (int q = 0; q < g.n; ++q)
    LDFT_REQUIRE(g.slot_n[q] == static_cast<std::size_t>(n), "device all-reduce sizes differ between ranks");
  auto lo = [&](int r) { return n * r / g.n; };
  const i64 c0 = lo(rank_), cn = lo(rank_ + 1) - c0;
  const gpuStream_t s = dev_->stream();
  const int me = dev_->id();
  if (cn > 0) {
    T* acc = reinterpret_cast<T*>(scratch(2 * static_cast<std::size_t>(cn)));
    T* stage = acc + cn;
    for (int q = 0; q < g.n; ++q) {
      const T* src = static_cast<const T*>(g.slot[q]) + c0;
      T* dst = q == 0 ? acc : stage;
      LDFT_CUDA(gpuMemcpyPeerAsync(dst, me, src, g.gpu[q], cn * sizeof(T), s));
      if (q > 0) parallel_for(*dev_, cn, [=] __device__(i64 i) { acc[i] += stage[i]; });
    }
    LDFT_CUDA(gpuMemcpyAsync(d + c0, acc, cn * sizeof(T), gpuMemcpyDeviceToDevice, s));
  }
  dev_->sync();
  barrier();
  for (int q = 0; q < g.n; ++q) {
    if (q == rank_) continue;
    const i64 q0 = lo(q), qn = lo(q + 1) - q0;
    if (qn > 0)
      LDFT_CUDA(gpuMemcpyPeerAsync(d + q0, me, static_cast<const T*>(g.slot[q]) + q0, g.gpu[q],
                                   qn * sizeof(T), s));
  }
  dev_->sync();
  barrier();  // (no rank changes its buffer before the others have read it)
}

void Comm::allreduce_device(double* d, i64 n) { allreduce_device_impl(d, n, kNcclFloat64); }
void Comm::allreduce_device(float* d, i64 n) { allreduce_device_impl(d, n, kNcclFloat32); }

void Comm::broadcast_device(double* d, i64 n, int root) {
  CommGroup& g = *g_;
  if (g.n == 1 || n <= 0) return;
  if (!g.device_ready.load(std::memory_order_acquire)) setup_device();
  if (g.lib) {
    submit(*this, g, {d, static_cast<std::size_t>(n), kNcclFloat64, root});
    return;
  }
  dev_->sync();
  g.slot[rank_] = d;
  g.slot_n[rank_] = static_cast<std::size_t>(n);
  barrier();
  if (rank_ != root) {
    LDFT_REQUIRE(g.slot_n[root] == static_cast<std::size_t>(n), "device broadcast sizes differ between ranks");
    LDFT_CUDA(gpuMemcpyPeerAsync(d, dev_->id(), g.slot[root], g.gpu[root], n * sizeof(double), dev_->stream()));
    dev_->sync();
  }
  barrier();
}

void Comm::allgather_device(void* d, const std::vector<Segment>& segments) {
  CommGroup& g = *g_;
  if (g.n == 1 || segments.empty()) return;
  if (!g.device_ready.load(std::memory_order_acquire)) setup_device();
  char* base = static_cast<char*>(d);
  if (g.lib) {
    submit(*this, g, {d, segments.size(), kNcclInt8, -2, &segments});
    return;
  }
  std::size_t total = 0;
  for (const Segment& s : segments) total = std::max(total, s.offset + s.bytes);
  dev_->sync();
  g.slot[rank_] = d;
  g.slot_n[rank_] = total;
  barrier();
  for (const Segment& s : segments) {
    if (s.owner == rank_ || s.bytes == 0) continue;
    LDFT_REQUIRE(g.slot_n[s.owner] == total, "device all-gather layouts differ between ranks");
    LDFT_CUDA(gpuMemcpyPeerAsync(base + s.offset, dev_->id(), static_cast<const char*>(g.slot[s.owner]) + s.offset,
                                 g.gpu[s.owner], s.bytes, dev_->stream()));
  }
  dev_->sync();
  barrier();
}

// ------------------------------------------------------------------------------------------ rank threads

RankThreads::RankThreads(std::vector<int> gpus, std::vector<Comm*> comms)
    : gpus_(std::move(gpus)), comms_(std::move(comms)), errors_(gpus_.size()) {
  LDFT_REQUIRE(!gpus_.empty() && comms_.size() == gpus_.size(), "RankThreads: one GPU and one Comm per rank");
  int count = 0;
  LDFT_CUDA(gpuGetDeviceCount(&count));
  for (int id : gpus_) LDFT_REQUIRE(id >= 0 && id < count, "gpus: invalid GPU ordinal " << id);
  try {
    for (int r = 1; r < size(); ++r) threads_.emplace_back([this, r] { loop(r); });
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(m_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
    throw;
  }
}

RankThreads::~RankThreads() {
  {
    std::lock_guard<std::mutex> lock(m_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto& t : threads_) t.join();
}

void RankThreads::loop(int r) {
  bool bound = gpuSetDevice(gpus_[r]) == gpuSuccess;
  long seen = 0;
  for (;;) {
    const std::function<void(int)>* task = nullptr;
    {
      std::unique_lock<std::mutex> lock(m_);
      cv_.wait(lock, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      task = task_;
    }
    std::string err;
    try {
      if (!bound) LDFT_CUDA(gpuSetDevice(gpus_[r]));
      bound = true;
      (*task)(r);
    } catch (const std::exception& e) {
      err = e.what();
    } catch (...) {
      err = "unknown error";
    }
    if (!err.empty() && comms_[r]) comms_[r]->abort("rank " + std::to_string(r) + ": " + err);
    {
      std::lock_guard<std::mutex> lock(m_);
      errors_[r] = err;
      if (--pending_ == 0) done_cv_.notify_all();
    }
  }
}

void RankThreads::run(const std::function<void(int)>& f) {
  {
    std::lock_guard<std::mutex> lock(m_);
    LDFT_REQUIRE(!task_, "concurrent calls on one rank group are unsupported");
    task_ = &f;
    pending_ = size() - 1;
    std::fill(errors_.begin(), errors_.end(), std::string());
    ++gen_;
  }
  cv_.notify_all();
  int prev = 0;
  (void)gpuGetDevice(&prev);
  std::string err;
  try {
    LDFT_CUDA(gpuSetDevice(gpus_[0]));
    f(0);
  } catch (const std::exception& e) {
    err = e.what();
  } catch (...) {
    err = "unknown error";
  }
  if (!err.empty() && comms_[0]) comms_[0]->abort("rank 0: " + err);
  (void)gpuSetDevice(prev);
  std::unique_lock<std::mutex> lock(m_);
  done_cv_.wait(lock, [&] { return pending_ == 0; });
  errors_[0] = err;
  task_ = nullptr;
  // the first error that is not another rank's abort seen through a collective
  std::string first;
  for (const std::string& e : errors_)
    if (!e.empty() && e.find("multi-GPU group aborted") == std::string::npos) {
      first = e;
      break;
    }
  if (first.empty())
    for (const std::string& e : errors_)
      if (!e.empty()) {
        first = e;
        break;
      }
  if (!first.empty()) LDFT_FAIL(first);
}

std::vector<int> parse_gpu_list(const std::string& s) {
  std::vector<int> out;
  LDFT_REQUIRE(s.empty() || s.back() != ',', "gpus: missing ordinal in '" << s << "'");
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    LDFT_REQUIRE(item.find_first_not_of(" \t") != std::string::npos, "gpus: missing ordinal in '" << s << "'");
    std::size_t pos = 0;
    int v = -1;
    try {
      v = std::stoi(item, &pos);
    } catch (...) {
      LDFT_FAIL("gpus: '" << s << "' is not a comma-separated list of GPU ordinals");
    }
    LDFT_REQUIRE(item.find_first_not_of(" \t", pos) == std::string::npos, "gpus: invalid ordinal in '" << s << "'");
    LDFT_REQUIRE(v >= 0, "gpus: negative ordinal in '" << s << "'");
    out.push_back(v);
  }
  return out;
}

}  // namespace ldft
