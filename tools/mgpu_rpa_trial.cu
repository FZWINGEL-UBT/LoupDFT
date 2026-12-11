// Standalone experiment for mgpu_rpa_trial.py. Not part of the engine or its public API.
// Closed-shell imaginary-frequency RI-dRPA (Eshuis, Yarkony & Furche, JCP 132, 234114 (2010)).
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "core/comm.hpp"
#include "core/device.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"

using namespace ldft;

int main(int argc, char** argv) try {
  LDFT_REQUIRE(argc == 3, "usage: mgpu_rpa_trial GPUs frequency|transition");
  const auto ids = parse_gpu_list(argv[1]);
  const int g = static_cast<int>(ids.size());
  const bool split = std::string(argv[2]) == "transition";
  LDFT_REQUIRE(split || std::string(argv[2]) == "frequency", "invalid decomposition");
  int n, nt, nw;
  std::cin >> n >> nt >> nw;
  LDFT_REQUIRE(std::cin && g > 0 && nt >= g && nw >= g && n > 0 && n <= 512 && nt <= 512 && nw <= 128,
               "invalid trial dimensions");
  std::vector<double> gaps(nt), b(n * nt), omega(nw), weights(nw);
  for (auto* a : {&gaps, &b, &omega, &weights})
    for (double& v : *a) std::cin >> v;
  LDFT_REQUIRE(std::cin, "incomplete trial data");
  auto comm = Comm::group(g);
  std::vector<Comm*> ranks;
  for (auto& c : comm) ranks.push_back(c.get());
  RankThreads team(ids, ranks);
  std::vector<double> energy(g);
  std::vector<std::size_t> payload(g), storage(g), upload(g), peak(g);
  std::vector<int> frequencies(g), transitions(g);
  team.run([&](int r) {
    Device dev(64ULL << 20);
    Comm& c = *ranks[r];
    c.attach(dev);
    c.setup_device();
    const int first = split ? nt * r / g : 0;
    const int count = split ? nt * (r + 1) / g - first : nt;
    const int start = split ? 0 : nw * r / g, end = split ? nw : nw * (r + 1) / g;
    transitions[r] = count;
    frequencies[r] = end - start;
    auto& a = dev.arena();
    const auto base = a.used();
    auto* bia = a.alloc<double>(n * count);
    auto* d = a.alloc<double>(count);
    auto* scaled = a.alloc<double>(n * count);
    auto* pi = a.alloc<double>(n * n);
    const bool factor = !split || r == 0;
    auto* mat = factor ? a.alloc<c64>(n * n) : nullptr;
    auto* terms = factor ? a.alloc<double>(n) : nullptr;
    std::vector<double> diagonal(n);
    storage[r] = sizeof(double) * n * count;
    dev.upload(bia, b.data() + first * n, storage[r]);
    dev.upload(d, gaps.data() + first, sizeof(double) * count);
    upload[r] = storage[r] + sizeof(double) * count;
    double e = 0;
    for (int k = start; k < end; ++k) {
      const double w2 = omega[k] * omega[k];
      parallel_for(dev, n * count, [=] __device__(i64 i) {
        const double gap = d[i / n];
        scaled[i] = bia[i] * sqrt(4 * gap / (gap * gap + w2));
      });
      gemm_batched(dev, 'N', 'T', n, n, count, 1., scaled, n, 0, scaled, n, 0, 0., pi, n, 0, 1);
      if (split && g > 1) {
        c.allreduce_device(pi, n * n);
        payload[r] += sizeof(double) * n * n;
      }
      if (!factor) continue;
      parallel_for(dev, n * n, [=] __device__(i64 i) { mat[i] = c64{pi[i] + (i % (n + 1) == 0), 0.}; });
      LDFT_REQUIRE(!dense_solver::potrf_batched(dev, mat, n, 1), "I + Pi not positive definite");
      parallel_for(dev, n, [=] __device__(i64 i) {
        const auto j = i * (n + 1);
        terms[i] = 2 * log(mat[j].re) - pi[j];
      });
      dev.download(diagonal.data(), terms, sizeof(double) * n);
      for (double x : diagonal) e += weights[k] * x;
    }
    if (!split && g > 1) {
      e = c.allreduce(e);
      payload[r] += sizeof(double);
    }
    energy[r] = e;
    dev.sync();
    peak[r] = a.high_water() - base;
  });
  std::cout << std::setprecision(17) << "{\"energy\":" << energy[0] << ",\"backend\":\""
            << (g == 1 ? "single" : comm[0]->backend()) << "\",\"ranks\":[";
  for (int r = 0; r < g; ++r)
    std::cout << (r ? "," : "") << "{\"gpu\":" << ids[r] << ",\"transitions\":" << transitions[r]
              << ",\"frequencies\":" << frequencies[r] << ",\"B_bytes\":" << storage[r]
              << ",\"H2D_bytes\":" << upload[r] << ",\"collective_input_bytes\":" << payload[r]
              << ",\"arena_peak_bytes\":" << peak[r] << "}";
  std::cout << "]}\n";
} catch (const std::exception& err) {
  std::cerr << err.what() << '\n';
  return 1;
}
