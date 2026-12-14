#include "core/comm.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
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
using nccl_reduce_t = int (*)(const void*, void*, std::size_t, int, int, int, ncclComm_t, void*);
using nccl_broadcast_t = int (*)(const void*, void*, std::size_t, int, int, ncclComm_t, void*);
using nccl_all_gather_t = int (*)(const void*, void*, std::size_t, int, ncclComm_t, void*);
using nccl_destroy_t = int (*)(ncclComm_t);
using nccl_status_t = int (*)(ncclComm_t, int*);
using nccl_error_t = const char* (*)(int);
using nccl_group_t = int (*)();
constexpr int kNcclInt8 = 0, kNcclFloat32 = 7, kNcclFloat64 = 8, kNcclSum = 0;
constexpr int kScatter = -2;  // stop after each rank sums its own equal-sized block

struct NcclLib {
  void* handle = nullptr;
  nccl_init_all_t init_all = nullptr;
  nccl_all_reduce_t all_reduce = nullptr;
  nccl_all_reduce_t reduce_scatter = nullptr;
  nccl_reduce_t reduce = nullptr;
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
      l->reduce_scatter = reinterpret_cast<nccl_all_reduce_t>(dlsym(h, "ncclReduceScatter"));
      l->reduce = reinterpret_cast<nccl_reduce_t>(dlsym(h, "ncclReduce"));
      l->broadcast = reinterpret_cast<nccl_broadcast_t>(dlsym(h, "ncclBroadcast"));
      l->all_gather = reinterpret_cast<nccl_all_gather_t>(dlsym(h, "ncclAllGather"));
      l->abort = reinterpret_cast<nccl_destroy_t>(dlsym(h, "ncclCommAbort"));
      l->destroy = reinterpret_cast<nccl_destroy_t>(dlsym(h, "ncclCommDestroy"));
      l->status = reinterpret_cast<nccl_status_t>(dlsym(h, "ncclCommGetAsyncError"));
      l->error = reinterpret_cast<nccl_error_t>(dlsym(h, "ncclGetErrorString"));
      l->group_start = reinterpret_cast<nccl_group_t>(dlsym(h, "ncclGroupStart"));
      l->group_end = reinterpret_cast<nccl_group_t>(dlsym(h, "ncclGroupEnd"));
      l->name = label;
      if (l->init_all && l->all_reduce && l->reduce && l->broadcast && l->abort && l->destroy && l->status &&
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

// A set of handles belongs to exactly one live group or the idle slot. Never
// retain rank threads, streams, Device pointers, requests or rendezvous state.
struct VendorTeam {
  const NcclLib& lib;
  std::vector<int> gpu;
  std::vector<ncclComm_t> handles;
  bool failed = true;

  VendorTeam(const NcclLib& lib, const std::vector<int>& ids) : lib(lib), gpu(ids), handles(ids.size()) {}

  ~VendorTeam() {
    // All operations are matched before launch. Never live-abort a blocking
    // communicator from a rank that observes another rank's exception.
    std::lock_guard<std::mutex> lock(vendor_mutex);
    int prev = 0;
    (void)gpuGetDevice(&prev);
    for (std::size_t q = 0; q < handles.size(); ++q) {
      if (!handles[q]) continue;
      (void)gpuSetDevice(gpu[q]);
      if (failed) lib.abort(handles[q]);
      else lib.destroy(handles[q]);
    }
    (void)gpuSetDevice(prev);
  }

  int status() const {
    for (auto h : handles) {
      int async = 0;
      const int st = lib.status(h, &async);
      if (st || async) return st ? st : async;
    }
    return 0;
  }
};

using Team = std::unique_ptr<VendorTeam>;

// One idle set at most, keyed by the exact *ordered* GPU list.
Team idle;

Team take_team(const std::vector<int>& gpu) {
  Team t;
  {
    std::lock_guard<std::mutex> lock(vendor_mutex);
    t = std::move(idle);
    if (t) {
      t->failed = t->status() != 0;
      if (!t->failed && t->gpu == gpu) return t;
    }
  }
  // Release a stale or mismatched team outside the lock, before allocating another.
  return {};
}

Team init_team(const NcclLib* lib, const std::vector<int>& gpu, bool worker) {
  auto t = std::make_unique<VendorTeam>(*lib, gpu);
  std::lock_guard<std::mutex> lock(vendor_mutex);
  // A fresh worker has no device to restore. Do not initialize GPU 0 unless selected.
  int prev = 0;
  if (worker) LDFT_CUDA(gpuSetDevice(gpu.front()));
  else LDFT_CUDA(gpuGetDevice(&prev));
  const int st = lib->init_all(t->handles.data(), static_cast<int>(gpu.size()), gpu.data());
  if (!worker) LDFT_CUDA(gpuSetDevice(prev));
  LDFT_REQUIRE(!st, lib->name << " initialization failed: " << (lib->error ? lib->error(st) : "?"));
  t->failed = false;
  return t;
}

template <class T>
struct PeerInputs {
  static constexpr int capacity = 8;
  const T* ptr[capacity];
};

struct Request {
  void* data;
  std::size_t count;
  int type, root;
  enum Kind { Sum, Broadcast, Gather } kind;
  const std::vector<Comm::Segment>* segments = nullptr;
  gpuStream_t transfer = nullptr;
};

}  // namespace

struct CommGroup {
  explicit CommGroup(int n) : n(n), slot(n, nullptr), slot_n(n, 0), dev(n, nullptr), gpu(n, -1), requests(n) {}
  const int n;
  std::mutex m;
  std::condition_variable cv;
  long gen = 0;
  int waiting = 0;
  std::atomic<bool> aborted{false};
  std::string why;
  std::vector<void*> slot;
  std::vector<std::size_t> slot_n;
  std::vector<Device*> dev;
  std::vector<int> gpu;
  // device path, decided at the first device collective
  std::atomic<bool> device_ready{false};
  std::string backend = "none";
  const NcclLib* lib = nullptr;
  Team team;
  // The worker owns its input, not a reference to this group. If construction
  // fails before the first collective, destruction joins it and frees the result.
  std::future<Team> pending;
  std::vector<Request> requests;
  std::vector<gpuEvent_t> peer_events;
  struct Transfer {
    gpuStream_t stream = nullptr;
    gpuEvent_t event = nullptr;
  };
  std::vector<Transfer> transfers;

  // Under m, never vendor_mutex: the initializer itself takes vendor_mutex.
  VendorTeam& vendor() {
    if (pending.valid()) team = pending.get();
    LDFT_REQUIRE(team && !team->failed, backend << " communicator unavailable");
    return *team;
  }
};

std::vector<std::unique_ptr<Comm>> Comm::group(int n) {
  LDFT_REQUIRE(n >= 1, "a group needs at least one rank");
  auto g = std::make_shared<CommGroup>(n);
  std::vector<std::unique_ptr<Comm>> out;
  for (int r = 0; r < n; ++r) out.emplace_back(new Comm(g, r));
  return out;
}

Comm::~Comm() {
  const auto t = g_->transfers.empty() ? CommGroup::Transfer{} : g_->transfers[rank_];
  if (g_->peer_events.empty() && !t.stream) return;
  int prev = 0;
  (void)gpuGetDevice(&prev);
  (void)gpuSetDevice(g_->gpu[rank_]);
  if (t.event) (void)gpuEventDestroy(t.event);
  if (t.stream) (void)gpuStreamDestroy(t.stream);
  if (!g_->peer_events.empty())
    for (int i = 0; i < 2; ++i)
      if (auto e = g_->peer_events[2 * rank_ + i]) (void)gpuEventDestroy(e);
  if (scratch_) (void)gpuFree(scratch_);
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
  if (g_->lib) g_->vendor();
  return g_->backend;
}

void Comm::retire_device_group() {
  auto& t = g_->team;
  if (!t || aborted() || t->failed || !Device::pool_enabled()) return;
  std::lock_guard<std::mutex> lock(vendor_mutex);
  // Register after the first successful initialization, so the idle handles
  // are released before the dynamically loaded library and GPU runtime exit.
  static const bool cleanup = std::atexit(Comm::release_cached_group) == 0;
  if (!cleanup || idle) return;
  t->failed = t->status() != 0;
  if (!t->failed) idle = std::move(t);
}

void Comm::release_cached_group() {
  Team t;
  {
    std::lock_guard<std::mutex> lock(vendor_mutex);
    t = std::move(idle);
  }
}

namespace {

// All submitted pointers stay live until completion. The last arrival does the shared work before
// releasing the others, avoiding another barrier and a handoff to a designated issuer. If it throws,
// RankThreads aborts the group and wakes the waiters.
template <class Finish>
void rendezvous(CommGroup& g, Finish finish) {
  std::unique_lock<std::mutex> lock(g.m);
  LDFT_REQUIRE(!g.aborted, "multi-GPU group aborted: " << g.why);
  const long gen = g.gen;
  if (++g.waiting == g.n) {
    finish();
    g.waiting = 0;
    ++g.gen;
    lock.unlock();
    g.cv.notify_all();
    return;
  }
  g.cv.wait(lock, [&] { return g.gen != gen || g.aborted; });
  LDFT_REQUIRE(!g.aborted, "multi-GPU group aborted: " << g.why);
}

template <class T>
void host_reduce(CommGroup& g, int rank, T* v, std::size_t n, Comm::Op op) {
  if (g.n == 1) return;
  g.slot[rank] = v;
  g.slot_n[rank] = n;
  rendezvous(g, [&] {
    for (auto count : g.slot_n)
      LDFT_REQUIRE(count == n, "collective sizes differ between ranks: " << count << " and " << n);
    if (!n) return;
    auto* out = static_cast<T*>(g.slot[0]);
    for (int q = 1; q < g.n; ++q) {
      const auto* s = static_cast<const T*>(g.slot[q]);
      for (std::size_t i = 0; i < n; ++i) {
        if (op == Comm::Op::Sum) out[i] += s[i];
        else if (op == Comm::Op::Max) out[i] = std::max(out[i], s[i]);
        else out[i] = std::min(out[i], s[i]);
      }
    }
    for (int q = 1; q < g.n; ++q) std::memcpy(g.slot[q], out, n * sizeof(T));
  });
}

}  // namespace

void Comm::barrier() {
  if (g_->n > 1) rendezvous(*g_, [] {});
}

void Comm::on_primary(void* ptr, const std::function<void(std::vector<void*>&, const std::vector<int>&)>& run) {
  g_->slot[rank_] = ptr;
  barrier();
  if (rank_ == 0) run(g_->slot, g_->gpu);
  // A throw on rank zero triggers the rank group's ordinary abort and
  // wakes every waiter. No slot can be reused before run has returned.
  barrier();
}

void Comm::allreduce(double* v, std::size_t n, Op op) { host_reduce(*g_, rank_, v, n, op); }
void Comm::allreduce(i64* v, std::size_t n, Op op) { host_reduce(*g_, rank_, v, n, op); }

void Comm::broadcast(void* v, std::size_t bytes, int root) {
  if (g_->n == 1) return;
  g_->slot[rank_] = v;
  g_->slot_n[rank_] = bytes;
  rendezvous(*g_, [&] {
    for (int q = 0; q < g_->n; ++q) {
      LDFT_REQUIRE(g_->slot_n[q] == bytes, "broadcast sizes differ between ranks");
      if (q != root && bytes) std::memcpy(g_->slot[q], g_->slot[root], bytes);
    }
  });
}

void Comm::broadcast(std::vector<double>& v, int root) {
  if (g_->n == 1) return;
  g_->slot[rank_] = &v;
  rendezvous(*g_, [&] {
    const auto& src = *static_cast<const std::vector<double>*>(g_->slot[root]);
    for (int q = 0; q < g_->n; ++q)
      if (q != root) *static_cast<std::vector<double>*>(g_->slot[q]) = src;
  });
}

std::vector<double> Comm::allgather(const std::vector<double>& v) {
  if (g_->n == 1) return v;
  struct Part {
    const std::vector<double>& src;
    std::vector<double> out;
  } part{v, {}};
  g_->slot[rank_] = &part;
  rendezvous(*g_, [&] {
    std::size_t total = 0;
    for (void* slot : g_->slot) total += static_cast<Part*>(slot)->src.size();
    part.out.reserve(total);
    for (void* slot : g_->slot) {
      const auto& src = static_cast<Part*>(slot)->src;
      part.out.insert(part.out.end(), src.begin(), src.end());
    }
    for (void* slot : g_->slot)
      if (slot != &part) static_cast<Part*>(slot)->out = part.out;
  });
  return std::move(part.out);
}

// ---------------------------------------------------------------------------------------------- devices

void Comm::setup_device(bool overlap) {
  CommGroup& g = *g_;
  if (g.n == 1 || g.device_ready.load(std::memory_order_acquire)) return;
  LDFT_REQUIRE(dev_, "Comm::attach before a device collective");
  rendezvous(g, [&] {
    std::vector<int> sorted = g.gpu;
    std::sort(sorted.begin(), sorted.end());
    const bool distinct = std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
    const NcclLib* lib = distinct && nccl_wanted() ? nccl_lib() : nullptr;
    const char* required = std::getenv("LOUPDFT_NCCL");
    const bool strict = required && std::strcmp(required, "1") == 0;
    LDFT_REQUIRE(!strict || lib, "LOUPDFT_NCCL=1 requires distinct GPUs and a loadable NCCL/RCCL library");
    if (lib) {
      g.lib = lib;
      g.backend = lib->name;
      g.transfers.resize(g.n);
      if (Device::pool_enabled()) g.team = take_team(g.gpu);
      if (!g.team) {
        if (overlap) g.pending = std::async(std::launch::async, init_team, lib, g.gpu, true);
        else g.team = init_team(lib, g.gpu, false);
      }
      g.device_ready.store(true, std::memory_order_release);
    } else {
      g.backend = "peer";
      g.peer_events.resize(2 * g.n);
    }
  });
  if (g.lib) return;
  for (int i = 0; i < 2; ++i)
    LDFT_CUDA(gpuEventCreateWithFlags(&g.peer_events[2 * rank_ + i], gpuEventDisableTiming));
  // Each rank needs read access to every source for a direct reduction.
  // An asymmetric link need not force other ranks to stage their inputs.
  direct_peers_ = true;
  for (int q = 0; q < g.n; ++q) {
    const int other = g.gpu[q];
    if (other == dev_->id()) continue;
    int can = 0;
    LDFT_CUDA(gpuDeviceCanAccessPeer(&can, dev_->id(), other));
    if (!can) {
      direct_peers_ = false;
      continue;
    }
    const gpuError_t e = gpuDeviceEnablePeerAccess(other, 0);
    if (e != gpuSuccess) {
      (void)gpuGetLastError();
      if (e != gpuErrorPeerAccessAlreadyEnabled) direct_peers_ = false;
    }
  }
  rendezvous(g, [&] { g.device_ready.store(true, std::memory_order_release); });
}

// A wait captures the event's current recording. Alternate two generations so the next recording
// cannot overtake a late wait: every rank has issued its waits before reaching the intervening barrier.
void Comm::peer_fence() {
  const int e = peer_epoch_;
  peer_epoch_ ^= 1;
  LDFT_CUDA(gpuEventRecord(g_->peer_events[2 * rank_ + e], dev_->stream()));
  barrier();
  for (int q = 0; q < g_->n; ++q)
    if (q != rank_) LDFT_CUDA(gpuStreamWaitEvent(dev_->stream(), g_->peer_events[2 * q + e], 0));
}

void* Comm::scratch(std::size_t bytes) {
  if (bytes > scratch_bytes_) {
    if (scratch_) {
      // The preceding peer fence queued waits, not a host-side completion.
      dev_->sync();
      LDFT_CUDA(gpuFree(scratch_));
    }
    scratch_ = nullptr;
    scratch_bytes_ = 0;
    LDFT_CUDA(gpuMalloc(&scratch_, bytes));
    scratch_bytes_ = bytes;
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
  rendezvous(g, [&] {
    for (const Request& other : g.requests) {
      LDFT_REQUIRE(other.kind == req.kind && other.type == req.type && other.count == req.count && other.root == req.root,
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
    auto& team = g.vendor();
    const auto& lib = team.lib;
    // Each batch may have a short remainder immediately following
    // the equal chunks. It must belong to the last owner: otherwise
    // the in-place NCCL receive would overwrite another rank's input.
    bool gather = req.segments && lib.all_gather && req.count % g.n == 0;
    for (std::size_t i = 0; gather && i < req.count; ++i) {
      const auto& s = (*req.segments)[i];
      const auto& first = (*req.segments)[i - i % g.n];
      const int rank = static_cast<int>(i % g.n);
      gather = s.owner == rank && first.bytes && s.offset == first.offset + rank * first.bytes &&
               (s.bytes == first.bytes || (rank + 1 == g.n && s.bytes > first.bytes));
    }
    std::lock_guard<std::mutex> lock(vendor_mutex);
    int st = lib.group_start();
    if (st == 0) {
      for (int q = 0; q < g.n; ++q) {
        auto* p = static_cast<char*>(g.requests[q].data);
        auto stream = g.requests[q].transfer;
        if (!stream) stream = g.dev[q]->stream();
        auto comm = team.handles[q];
        int rc = 0;
        if (req.kind == Request::Sum && req.root == kScatter) {
          // NCCL User Guide, In-place Operations: recvbuff = sendbuff + rank * recvcount.
          const auto count = req.count / g.n;
          rc = lib.reduce_scatter(p, p + q * count * sizeof(double), count, req.type, kNcclSum, comm, stream);
        } else if (req.kind == Request::Sum) {
          rc = req.root == -1 ? lib.all_reduce(p, p, req.count, req.type, kNcclSum, comm, stream)
                              : lib.reduce(p, p, req.count, req.type, kNcclSum, req.root, comm, stream);
        } else if (req.kind == Request::Broadcast) {
          rc = lib.broadcast(p, p, req.count, req.type, req.root, comm, stream);
        } else {
          for (std::size_t i = 0; i < req.count; i += gather ? g.n : 1) {
            const auto& s = (*req.segments)[i];
            if (!s.bytes) continue;
            auto* dst = p + s.offset;
            std::size_t bytes = s.bytes;
            int owner = s.owner;
            if (gather) {
              const int err = lib.all_gather(dst + q * bytes, dst, bytes, kNcclInt8, comm, stream);
              if (!rc) rc = err;
              const auto& last = (*req.segments)[i + g.n - 1];
              if (last.bytes == bytes) continue;
              dst += g.n * bytes;
              bytes = last.bytes - bytes;
              owner = last.owner;
            }
            const int err = lib.broadcast(dst, dst, bytes, kNcclInt8, owner, comm, stream);
            if (!rc) rc = err;
          }
        }
        if (!st) st = rc;
      }
      const int end = lib.group_end();
      if (!st) st = end;
    }
    if (!st) st = team.status();
    team.failed = st != 0;
    LDFT_REQUIRE(!st, g.backend << " collective failed: " << (lib.error ? lib.error(st) : "?"));
  });
}

// One transfer stream per participating rank, acquired on its first
// overlapped collective. Both waits capture the last record issued by
// this rank, so subsequent panels can reuse the event immediately.
void submit_with_work(Comm& c, CommGroup& g, Request req, const std::function<void()>& independent) {
  if (!independent) return submit(c, g, req);
  auto& t = g.transfers[c.rank()];
  if (!t.stream) {
    LDFT_CUDA(gpuStreamCreateWithFlags(&t.stream, gpuStreamNonBlocking));
    LDFT_CUDA(gpuEventCreateWithFlags(&t.event, gpuEventDisableTiming));
  }
  const auto compute = c.device()->stream();
  LDFT_CUDA(gpuEventRecord(t.event, compute));
  LDFT_CUDA(gpuStreamWaitEvent(t.stream, t.event, 0));
  req.transfer = t.stream;
  submit(c, g, req);
  LDFT_CUDA(gpuEventRecord(t.event, t.stream));
  try {
    independent();
  } catch (...) {
    // Unwinding may release the input arena immediately.
    (void)gpuStreamSynchronize(t.stream);
    throw;
  }
  LDFT_CUDA(gpuStreamWaitEvent(compute, t.event, 0));
}

}  // namespace

template <class T>
void Comm::reduce_device_impl(T* d, i64 n, int nccl_type, int root) {
  CommGroup& g = *g_;
  if (g.n == 1 || n <= 0) return;
  if (!g.device_ready.load(std::memory_order_acquire)) setup_device();
  if (g.lib) {
    submit(*this, g, {d, static_cast<std::size_t>(n), nccl_type, root, Request::Sum});
    return;
  }
  // Rank r reads and writes only chunk r until the gather. A rooted sum can send that chunk
  // straight to root: the only reader of root's corresponding input is this same stream.
  g.slot[rank_] = d;
  g.slot_n[rank_] = static_cast<std::size_t>(n);
  peer_fence();
  for (int q = 0; q < g.n; ++q)
    LDFT_REQUIRE(g.slot_n[q] == static_cast<std::size_t>(n), "device reduction sizes differ between ranks");
  auto lo = [&](int r) { return n * r / g.n; };
  const i64 c0 = lo(rank_), cn = lo(rank_ + 1) - c0;
  const gpuStream_t s = dev_->stream();
  const int me = dev_->id();
  // Pass the addresses by value: slot[] is reused as soon as the ranks
  // leave the fence. One writer per element, including on a remote root.
  // No staging allocation or scratch growth with peer reads in flight.
  if (cn > 0 && direct_peers_ && g.n <= PeerInputs<T>::capacity) {
    PeerInputs<T> src{};
    const int nr = g.n;
    for (int q = 0; q < nr; ++q) src.ptr[q] = static_cast<const T*>(g.slot[q]) + c0;
    T* dst = (root < 0 ? d : static_cast<T*>(g.slot[root])) + c0;
    parallel_for(*dev_, cn, [=] __device__(i64 i) {
      T sum = src.ptr[0][i];
      for (int q = 1; q < nr; ++q) sum += src.ptr[q][i];
      dst[i] = sum;
    });
  } else if (cn > 0) {
    // Preserve rank order without staging our own input or copying the final sum back locally.
    T* work = static_cast<T*>(scratch((rank_ == 0 ? 1 : 2) * cn * sizeof(T)));
    T* acc = rank_ == 0 ? d + c0 : work;
    T* stage = rank_ == 0 ? work : work + cn;
    if (rank_ != 0)
      LDFT_CUDA(gpuMemcpyPeerAsync(acc, me, static_cast<const T*>(g.slot[0]) + c0, g.gpu[0], cn * sizeof(T), s));
    for (int q = 1; q < g.n; ++q) {
      const T* in = d + c0;
      if (q != rank_) {
        const T* src = static_cast<const T*>(g.slot[q]) + c0;
        LDFT_CUDA(gpuMemcpyPeerAsync(stage, me, src, g.gpu[q], cn * sizeof(T), s));
        in = stage;
      }
      T* out = q == g.n - 1 ? d + c0 : acc;
      parallel_for(*dev_, cn, [=] __device__(i64 i) { out[i] = acc[i] + in[i]; });
    }
    if (root >= 0 && rank_ != root)
      LDFT_CUDA(gpuMemcpyPeerAsync(static_cast<T*>(g.slot[root]) + c0, g.gpu[root], d + c0, me, cn * sizeof(T), s));
  }
  peer_fence();
  if (root != -1) return;
  for (int q = 0; q < g.n; ++q) {
    if (q == rank_) continue;
    const i64 q0 = lo(q), qn = lo(q + 1) - q0;
    if (qn > 0)
      LDFT_CUDA(gpuMemcpyPeerAsync(d + q0, me, static_cast<const T*>(g.slot[q]) + q0, g.gpu[q],
                                   qn * sizeof(T), s));
  }
  peer_fence();
}

void Comm::allreduce_device(double* d, i64 n) { reduce_device_impl(d, n, kNcclFloat64, -1); }
void Comm::allreduce_device(float* d, i64 n) { reduce_device_impl(d, n, kNcclFloat32, -1); }

void Comm::reduce_device(double* d, i64 n, int root) {
  LDFT_REQUIRE(root >= 0 && root < size(), "invalid reduction root " << root);
  reduce_device_impl(d, n, kNcclFloat64, root);
}

void Comm::reduce_scatter_device(double* d, i64 count, const std::function<void()>& independent) {
  if (size() > 1 && count > 0) {
    if (!g_->device_ready.load(std::memory_order_acquire)) setup_device();
    if (g_->lib && g_->lib->reduce_scatter)
      return submit_with_work(*this, *g_, {d, static_cast<std::size_t>(count * size()), kNcclFloat64, kScatter,
                                           Request::Sum}, independent);
    if (g_->lib) {
      for (int r = 0; r < size(); ++r) reduce_device(d + r * count, count, r);
    } else {
      reduce_device_impl(d, count * size(), kNcclFloat64, kScatter);
    }
  }
  if (independent) independent();
}

void Comm::broadcast_device(double* d, i64 n, int root) {
  CommGroup& g = *g_;
  if (g.n == 1 || n <= 0) return;
  if (!g.device_ready.load(std::memory_order_acquire)) setup_device();
  if (g.lib) {
    submit(*this, g, {d, static_cast<std::size_t>(n), kNcclFloat64, root, Request::Broadcast});
    return;
  }
  g.slot[rank_] = d;
  g.slot_n[rank_] = static_cast<std::size_t>(n);
  peer_fence();
  if (rank_ != root) {
    LDFT_REQUIRE(g.slot_n[root] == static_cast<std::size_t>(n), "device broadcast sizes differ between ranks");
    LDFT_CUDA(gpuMemcpyPeerAsync(d, dev_->id(), g.slot[root], g.gpu[root], n * sizeof(double), dev_->stream()));
  }
  peer_fence();
}

bool Comm::has_uniform_gather() const {
  return g_->device_ready.load(std::memory_order_acquire) && g_->lib && g_->lib->all_gather;
}

bool Comm::vendor_ready() const {
  std::lock_guard<std::mutex> lock(g_->m);
  return g_->team || (g_->pending.valid() &&
                      g_->pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready);
}

void Comm::allgather_device(void* d, const std::vector<Segment>& segments,
                            const std::function<void()>& independent) {
  CommGroup& g = *g_;
  if (g.n == 1 || segments.empty()) {
    if (independent) independent();
    return;
  }
  if (!g.device_ready.load(std::memory_order_acquire)) setup_device();
  char* base = static_cast<char*>(d);
  if (g.lib) {
    return submit_with_work(*this, g, {d, segments.size(), kNcclInt8, -1, Request::Gather, &segments}, independent);
  }
  std::size_t total = 0;
  for (const Segment& s : segments) total = std::max(total, s.offset + s.bytes);
  g.slot[rank_] = d;
  g.slot_n[rank_] = total;
  peer_fence();
  for (const Segment& s : segments) {
    if (s.owner == rank_ || s.bytes == 0) continue;
    LDFT_REQUIRE(g.slot_n[s.owner] == total, "device all-gather layouts differ between ranks");
    LDFT_CUDA(gpuMemcpyPeerAsync(base + s.offset, dev_->id(), static_cast<const char*>(g.slot[s.owner]) + s.offset,
                                 g.gpu[s.owner], s.bytes, dev_->stream()));
  }
  peer_fence();
  if (independent) independent();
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
