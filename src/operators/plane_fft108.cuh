// One FP32 108x108 plane per block. The plane stays in shared memory between axes.
namespace ldft::fusedx {
template <bool axis, bool inverse>
__device__ __forceinline__ void plane_axis108(c32* tile) {
  // Four lanes share a line. Fourteen warps cover 112 lines; the unused four still
  // participate in shuffles and barriers without touching the 108-line tile.
  const int lane = threadIdx.x % 32, line = (threadIdx.x / 32) * 8 + lane % 8;
  const int group = lane / 8, residue = group / 2 + (group % 2) * 2;
  c32 f[27];
#pragma unroll
  for (int k = 0; k < 27; ++k) {
    const int x = 27 * group + k, pos = axis ? x * 109 + line : line * 109 + x;
    c32 in = line < 108 ? tile[pos] : c32{0, 0};
    if constexpr (!inverse)
      in.im = -in.im;
    const auto v = exchange108(in, 16);
    auto u = group < 2 ? fx_add(in, v) : fx_sub(v, in);
    if (group == 3)
      u = fx_rot(u);
    const auto w = exchange108(u, 8);
    const auto y = group % 2 ? fx_sub(w, u) : fx_add(u, w);
    f[k] = fx_mul(y, float(coop108_cos[group][k]), float(coop108_sin[group][k]));
  }
  __syncthreads();
  inner108<float, true>(f);
  if (line < 108) {
#pragma unroll
    for (int k = 0; k < 27; ++k) {
      const int x = residue + 4 * ((k % 3) * 9 + (k / 3 % 3) * 3 + k / 9);
      const int p = axis ? x * 109 + line : line * 109 + x;
      auto v = f[k];
      if constexpr (!inverse)
        v.im = -v.im;
      tile[p] = v;
    }
  }
  __syncthreads();
}
template <bool inverse>
__global__ __launch_bounds__(448) void plane108(c32* boxes, int positives, int gap) {
  extern __shared__ float storage[];
  auto tile = reinterpret_cast<c32*>(storage);
  // Block indices enumerate occupied (x, box) planes. Jump over the unused x range
  // between the nonnegative and negative reciprocal indices.
  const int plane = blockIdx.x + (blockIdx.x < positives ? 0 : gap);
  c32* data = boxes + static_cast<i64>(plane) * 108 * 108;
  // Global rows have stride 108; shared rows use stride 109 for the transposed pass.
  for (int i = threadIdx.x; i < 108 * 108; i += 448)
    tile[(i / 108) * 109 + i % 108] = data[i];
  __syncthreads();
  plane_axis108<true, inverse>(tile);
  plane_axis108<false, inverse>(tile);
  for (int i = threadIdx.x; i < 108 * 108; i += 448)
    data[i] = tile[(i / 108) * 109 + i % 108];
}
}
