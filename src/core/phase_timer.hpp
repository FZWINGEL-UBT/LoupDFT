// Layer 0 (core): opt-in phase timer for the Gaussian engine (LOUPDFT_GTO_PROFILE=1).
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "core/device.hpp"

namespace ldft {

// LOUPDFT_GTO_PROFILE=1: synchronised wall time per phase, printed to stderr when the scope ends.
class PhaseTimer {
 public:
  PhaseTimer(const Device& dev, const char* what) : dev_(dev), what_(what) {
    const char* e = std::getenv("LOUPDFT_GTO_PROFILE");
    on_ = e && *e && *e != '0';
    if (on_) {
      dev_.sync();
      last_ = std::chrono::steady_clock::now();
    }
  }
  void mark(const char* phase) {
    if (!on_) return;
    dev_.sync();
    const auto now = std::chrono::steady_clock::now();
    t_[phase] += std::chrono::duration<double>(now - last_).count();
    last_ = now;
  }
  ~PhaseTimer() {
    if (!on_) return;
    std::fprintf(stderr, "[gto %s]", what_);
    for (const auto& kv : t_) std::fprintf(stderr, " %s %.3f", kv.first.c_str(), kv.second);
    std::fprintf(stderr, "\n");
  }

 private:
  const Device& dev_;
  const char* what_;
  bool on_ = false;
  std::chrono::steady_clock::time_point last_;
  std::map<std::string, double> t_;
};

}  // namespace ldft
