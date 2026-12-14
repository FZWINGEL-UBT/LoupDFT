// Layer 0 (core): one calculation spread over several GPUs of one node (PLAN.md section 15).
//
// A group of G ranks in one process, each a host thread bound to its GPU with a Device of its own. Every
// collective below is called by all ranks of the group, in the same order and with matching sizes; it
// returns the same bits to every recipient (sums are taken in rank order or by NCCL/RCCL).
//
// Device data go through NCCL (CUDA) or RCCL (ROCm), opened with dlopen at device setup
// when every rank has a GPU of its own (LOUPDFT_NCCL=0: never), or else through peer copies
// (direct loads where all sources are accessible, gpuMemcpyPeerAsync otherwise): a reduce-scatter in
// rank order and an all-gather. Several ranks on one GPU take the peer path: that is how a multi-GPU run is tested on
// one card.
//
// Errors: a rank that fails calls abort() (RankThreads does it for its tasks); the collectives of the other
// ranks then throw instead of waiting for it.
#pragma once
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/types.hpp"

namespace ldft {

class Device;
struct CommGroup;

class Comm {
 public:
  enum class Op { Sum, Max, Min };

  // A group of n ranks: one Comm per rank, each to be used by its rank's thread only.
  static std::vector<std::unique_ptr<Comm>> group(int n);
  ~Comm();
  Comm(const Comm&) = delete;
  Comm& operator=(const Comm&) = delete;

  int rank() const { return rank_; }
  int size() const;
  // This rank's device, before its first device collective (from the rank's thread).
  void attach(Device& dev);
  // Collective. With overlap, start vendor initialization now and join it
  // at the first device collective or backend query. Peer setup is synchronous.
  void setup_device(bool overlap = false);
  // Owner only, after every rank stream has completed successfully and no more calls can follow.
  void retire_device_group();
  static void release_cached_group();
  Device* device() const { return dev_; }

  void barrier();
  // In-process collective. Hold each rank at the call while the primary
  // thread operates on its pointer and device ordinal, in rank order.
  void on_primary(void* ptr, const std::function<void(std::vector<void*>&, const std::vector<int>&)>& run);
  // Host data, in place.
  void allreduce(double* v, std::size_t n, Op op = Op::Sum);
  void allreduce(i64* v, std::size_t n, Op op = Op::Sum);
  double allreduce(double v, Op op = Op::Sum) {
    allreduce(&v, 1, op);
    return v;
  }
  i64 allreduce(i64 v, Op op = Op::Sum) {
    allreduce(&v, 1, op);
    return v;
  }
  void allreduce(std::vector<double>& v, Op op = Op::Sum) { allreduce(v.data(), v.size(), op); }
  bool any(bool v) { return allreduce(static_cast<i64>(v), Op::Max) != 0; }
  void broadcast(void* v, std::size_t bytes, int root = 0);
  // root's vector, resized on the others
  void broadcast(std::vector<double>& v, int root = 0);
  // every rank's v, concatenated in rank order
  std::vector<double> allgather(const std::vector<double>& v);

  // Device data on this rank's stream: summed over the ranks (n doubles), or root's copy. Stream-ordered:
  // the result is there for later work on the device's stream (and for its downloads).
  void allreduce_device(double* d, i64 n);
  void allreduce_device(float* d, i64 n);
  // As above, but only root consumes the sum. The other ranks' buffers are unspecified on return.
  void reduce_device(double* d, i64 n, int root = 0);
  // In-place: size() adjacent blocks of count doubles in, rank()'s summed block
  // at d + rank() * count out. The other blocks are unspecified on return.
  // Independent work has the same stream and aliasing contract as allgather_device.
  void reduce_scatter_device(double* d, i64 count, const std::function<void()>& independent = {});
  // Public because device lambdas may not sit in private members; root = -1 sends to all.
  template <class T>
  void reduce_device_impl(T* d, i64 n, int nccl_type, int root);
  void broadcast_device(double* d, i64 n, int root = 0);
  // Device all-gather in place: every rank passes its own buffer `d` of the same layout and the same list of
  // byte segments, segment i written by rank owner[i]; afterwards every rank's buffer holds every segment
  // (band-split products, PLAN.md section 15 stage B). One round: NCCL/RCCL broadcasts in a group, or peer
  // copies between two barriers.
  struct Segment {
    std::size_t offset, bytes;
    int owner;
  };
  // After setup_device: equal segments can use one vendor gather.
  // An extra tail on the last rank is broadcast separately. Does
  // not wait for asynchronous communicator initialization.
  bool has_uniform_gather() const;
  // Query once on the owner between rank jobs, not independently per rank.
  bool vendor_ready() const;
  // Optional independent work uses the rank's compute stream, must not
  // access d or issue collectives. On a vendor team the transfer overlaps
  // that work; both are ordered before subsequent compute on each rank.
  void allgather_device(void* d, const std::vector<Segment>& segments,
                        const std::function<void()>& independent = {});

  // Wakes every rank: their collectives throw from now on. The first reason is kept.
  void abort(const std::string& why) noexcept;
  bool aborted() const;
  // "nccl", "rccl" or "peer" (the device path the group took; "none" before the first device collective)
  std::string backend() const;

 private:
  Comm(std::shared_ptr<CommGroup> g, int rank) : g_(std::move(g)), rank_(rank) {}
  void* scratch(std::size_t bytes);
  void peer_fence();
  int peer_epoch_ = 0;
  bool direct_peers_ = false;
  std::shared_ptr<CommGroup> g_;
  int rank_;
  Device* dev_ = nullptr;
  void* scratch_ = nullptr;  // peer path: up to two chunks
  std::size_t scratch_bytes_ = 0;
};

// Persistent host threads for ranks 1 .. n-1, each bound to its GPU; rank 0 runs on the calling thread
// (bound to its GPU for the call). run(f) calls f(rank) on every rank and returns when all are done; if
// any throws, the group is aborted (the others' collectives throw) and the first real error is rethrown.
class RankThreads {
 public:
  RankThreads(std::vector<int> gpus, std::vector<Comm*> comms);
  ~RankThreads();
  RankThreads(const RankThreads&) = delete;
  RankThreads& operator=(const RankThreads&) = delete;
  int size() const { return static_cast<int>(gpus_.size()); }
  void run(const std::function<void(int)>& f);

 private:
  void loop(int r);
  std::vector<int> gpus_;
  std::vector<Comm*> comms_;
  std::vector<std::thread> threads_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(int)>* task_ = nullptr;
  long gen_ = 0;
  int pending_ = 0;
  bool stop_ = false;
  std::vector<std::string> errors_;
};

// "0,1,2,3" (or "0,0": two ranks on GPU 0) -> GPU ordinals; "" -> {}.
std::vector<int> parse_gpu_list(const std::string& s);

}  // namespace ldft
