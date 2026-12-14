// Layer 1: a dense eigenproblem on one in-process GPU team. The root
// owns the vendor context; all ranks own tiles and solver workspace.
#pragma once
#include <memory>

#include "core/types.hpp"

namespace ldft {
class Device;

class DistributedRitz {
 public:
  DistributedRitz();
  ~DistributedRitz();
  bool enabled(int n) const;

  // A is replicated on input (upper triangle). Only columns [0,keep)
  // and, if requested, the corresponding values are replicated on exit.
  template <class R>
  void solve(Device& dev, Cplx<R>* a, int n, double* w, bool real, int keep, bool fp32);

  struct Context;  // Public type for CUDA extended lambdas; the handle is private.

 private:
  std::unique_ptr<Context> context_;
};
}  // namespace ldft
