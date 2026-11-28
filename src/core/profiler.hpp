// Layer 0 (core): wall-clock accounting per named phase.
//
// Off by default. When enabled, a ScopedTimer waits for the device at its start and at its end, so the
// time of asynchronous work is attributed to the phase that queued it (and the run is slightly slower).
#pragma once
#include <chrono>
#include <map>
#include <string>

namespace ldft {

class Profiler {
 public:
  bool enabled = false;
  void add(const std::string& name, double seconds) {
    auto& e = entries_[name];
    e.seconds += seconds;
    ++e.calls;
  }
  void reset() { entries_.clear(); }
  // One line per phase: name, calls, seconds; sorted by time.
  std::string report() const;

 private:
  struct Entry {
    double seconds = 0.0;
    long calls = 0;
  };
  std::map<std::string, Entry> entries_;
};

}  // namespace ldft
