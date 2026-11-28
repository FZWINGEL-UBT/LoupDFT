#include "core/profiler.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace ldft {

std::string Profiler::report() const {
  std::vector<std::pair<std::string, Entry>> v(entries_.begin(), entries_.end());
  std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.seconds > b.second.seconds; });
  std::string out;
  char line[160];
  for (const auto& kv : v) {
    std::snprintf(line, sizeof(line), "%-28s %8ld calls %12.6f s\n", kv.first.c_str(), kv.second.calls,
                  kv.second.seconds);
    out += line;
  }
  return out;
}

}  // namespace ldft
