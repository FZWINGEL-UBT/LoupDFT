// Layer 0 (core): one exception type and the checks every layer uses.
#pragma once
#include <sstream>
#include <stdexcept>
#include <string>

namespace ldft {

class Error : public std::runtime_error {
 public:
  explicit Error(const std::string& what) : std::runtime_error(what) {}
};

[[noreturn]] inline void fail(const char* file, int line, const std::string& msg) {
  std::ostringstream os;
  os << msg << " [" << file << ":" << line << "]";
  throw Error(os.str());
}

}  // namespace ldft

#define LDFT_FAIL(msg)                                    \
  do {                                                    \
    std::ostringstream ldft_os_;                          \
    ldft_os_ << msg;                                      \
    ::ldft::fail(__FILE__, __LINE__, ldft_os_.str());     \
  } while (0)

#define LDFT_REQUIRE(cond, msg)                           \
  do {                                                    \
    if (!(cond)) LDFT_FAIL(msg);                          \
  } while (0)

// Status checks of the GPU runtime and libraries (core/gpu_api.hpp names them). Each library reports success as 0.
#define LDFT_CUDA(expr)                                                                  \
  do {                                                                                   \
    gpuError_t ldft_e_ = (expr);                                                        \
    if (ldft_e_ != gpuSuccess) LDFT_FAIL(LDFT_GPU_VENDOR ": " << gpuGetErrorString(ldft_e_) << " in " #expr); \
  } while (0)

#define LDFT_LIB(name, expr)                                                             \
  do {                                                                                   \
    int ldft_e_ = static_cast<int>(expr);                                                \
    if (ldft_e_ != 0) LDFT_FAIL(name " status " << ldft_e_ << " in " #expr);             \
  } while (0)
