// Layer 5 (api): exception boundary of the C interface and the device the test hooks share.
#pragma once
#include <exception>
#include <string>

#include "core/device.hpp"

namespace ldft {

std::string& last_error();

// Runs f, turning any exception into a non-zero return code and a stored message.
template <class F>
int guarded(F&& f) noexcept {
  try {
    f();
    return 0;
  } catch (const std::exception& e) {
    last_error() = e.what();
    return 1;
  } catch (...) {
    last_error() = "unknown error";
    return 2;
  }
}

// One lazily created device for the test hooks (arena size: LDFT_TEST_ARENA_MB, default 768).
Device& test_device();

}  // namespace ldft
