#include "api/guard.hpp"
#include "core/comm.hpp"
#include "core/device.hpp"

#include <cstdlib>
#include <memory>

#include "loupdft.h"
#include "numerics/host_lapack.hpp"

namespace ldft {

std::string& last_error() {
  static thread_local std::string msg;
  return msg;
}

Device& test_device() {
  static std::unique_ptr<Device> dev;
  if (!dev) {
    std::size_t mb = 768;
    if (const char* e = std::getenv("LDFT_TEST_ARENA_MB")) mb = static_cast<std::size_t>(std::atoll(e));
    dev = std::make_unique<Device>(mb << 20);
  }
  return *dev;
}

}  // namespace ldft

extern "C" {

const char* ldft_version(void) { return "0.1.0"; }
const char* ldft_last_error(void) { return ldft::last_error().c_str(); }

void ldft_set_host_lapack(const char* path) { ldft::host_lapack::set_library(path ? path : ""); }
const char* ldft_host_lapack(void) {
  static thread_local std::string path;
  path = ldft::host_lapack::library();
  return path.c_str();
}

int ldft_release_cached_devices(void) {
  ldft::Comm::release_cached_group();
  return ldft::Device::drain_pool();
}
int ldft_cached_devices(void) { return ldft::Device::pooled(); }

}  // extern "C"
