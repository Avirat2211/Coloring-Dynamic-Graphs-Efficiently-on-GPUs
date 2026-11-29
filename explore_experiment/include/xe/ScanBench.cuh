// E3: read-path benchmark. One warp per vertex reads the color of every neighbor through
// the storage's view, exactly the access pattern of LVCU's Resolve/Recolor kernels, but
// over the whole graph. Untimed for LVCU; it measures how fast each layout can be read and
// how that changes as updates age the structure (Meerkat keeps tombstones and grows slab
// chains; Hornet and cuSTINGER fill holes; CSR is rebuilt compact every batch).
#pragma once

#include <algorithm>
#include <cstdint>

#include "lvcu/LVCU.cuh"

namespace xe {

template <typename View>
__global__ void ScanNeighborsKernel(View G, uint32_t N, const uint32_t *Color, uint32_t *Sink) {
  const uint32_t Lane = lvcu::LaneId();
  uint32_t Acc = 0;
  for (uint32_t V = lvcu::WarpId(); V < N; V += lvcu::NumWarps()) {
    G.ForEachNeighborWarp(V, Lane, [&](uint32_t U, bool Valid) {
      if (Valid)
        Acc += lvcu::LoadColor(Color, U);
      return false;
    });
  }
  if (Acc == 0x9E3779B9u) // practically never true; keeps the loads alive
    *Sink = Acc;
}

template <typename View>
__global__ void CountNeighborsKernel(View G, uint32_t N, unsigned long long *Count) {
  __shared__ unsigned long long BlockSum;
  if (threadIdx.x == 0)
    BlockSum = 0;
  __syncthreads();
  const uint32_t Lane = lvcu::LaneId();
  unsigned long long Local = 0;
  for (uint32_t V = lvcu::WarpId(); V < N; V += lvcu::NumWarps()) {
    G.ForEachNeighborWarp(V, Lane, [&](uint32_t, bool Valid) {
      Local += __popc(__ballot_sync(lvcu::kFullMask, Valid));
      return false;
    });
  }
  if (Lane == 0)
    atomicAdd(&BlockSum, Local);
  __syncthreads();
  if (threadIdx.x == 0)
    atomicAdd(Count, BlockSum);
}

class ScanBench {
public:
  explicit ScanBench(uint32_t N) : N(N) {
    LVCU_CHECK(cudaMalloc(&Color, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
    LVCU_CHECK(cudaMemset(Color, 0, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
    LVCU_CHECK(cudaMalloc(&Sink, sizeof(uint32_t)));
    LVCU_CHECK(cudaMalloc(&Count, sizeof(unsigned long long)));
  }
  ~ScanBench() {
    cudaFree(Color);
    cudaFree(Sink);
    cudaFree(Count);
  }
  ScanBench(const ScanBench &) = delete;
  ScanBench &operator=(const ScanBench &) = delete;

  // Best of Reps full scans, in ms; Entries = valid neighbors seen (both directions).
  template <typename View> float Run(View G, unsigned long long &Entries, int Reps = 3) {
    LVCU_CHECK(cudaMemset(Count, 0, sizeof(unsigned long long)));
    CountNeighborsKernel<<<lvcu::WarpGrid(N), lvcu::kBlockSize>>>(G, N, Count);
    LVCU_CHECK(cudaMemcpy(&Entries, Count, sizeof(Entries), cudaMemcpyDeviceToHost));
    float Best = 1e30f;
    lvcu::GpuTimer T;
    for (int R = 0; R < Reps; ++R) {
      T.Begin();
      ScanNeighborsKernel<<<lvcu::WarpGrid(N), lvcu::kBlockSize>>>(G, N, Color, Sink);
      Best = std::min(Best, T.End());
    }
    return Best;
  }

private:
  uint32_t N;
  uint32_t *Color = nullptr, *Sink = nullptr;
  unsigned long long *Count = nullptr;
};

} // namespace xe
