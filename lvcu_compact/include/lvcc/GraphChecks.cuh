// GPU-side graph statistics and checks used by the driver:
//   MaxDegree        input of the maxdeg color trigger
//   CheckAdjacency   every vertex's neighbor set, read through the same view the LVCU
//                    kernels use, must equal the host reference (catches lost,
//                    duplicated or stale keys after storage compaction)
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include "lvcc/LVCUEngine.cuh"
#include "lvcc/RefGraph.h"

namespace lvcc {

template <typename View> __global__ void MaxDegreeKernel(View G, uint32_t N, uint32_t *Out) {
  uint32_t M = 0;
  for (uint32_t V = blockIdx.x * blockDim.x + threadIdx.x; V < N; V += gridDim.x * blockDim.x)
    M = max(M, G.Degree(V));
#pragma unroll
  for (int Off = 16; Off > 0; Off >>= 1)
    M = max(M, __shfl_xor_sync(0xFFFFFFFFu, M, Off));
  if ((threadIdx.x & 31u) == 0)
    atomicMax(Out, M);
}

// Max degree from Meerkat's degree counters. O(n). Scratch: one device uint32.
template <typename View> uint32_t MaxDegree(View G, uint32_t N, uint32_t *Scratch) {
  LVCU_CHECK(cudaMemset(Scratch, 0, sizeof(uint32_t)));
  MaxDegreeKernel<<<ThreadGrid(N), kBlockSize>>>(G, N, Scratch);
  uint32_t H = 0;
  LVCU_CHECK(cudaMemcpy(&H, Scratch, sizeof(H), cudaMemcpyDeviceToHost));
  return H;
}

// Number of valid neighbors seen by the view (not Meerkat's degree counter).
template <typename View> __global__ void ViewDegreeKernel(View G, uint32_t N, uint32_t *Out) {
  const uint32_t Lane = lvcu::LaneId();
  for (uint32_t V = lvcu::WarpId(); V < N; V += lvcu::NumWarps()) {
    uint32_t C = 0;
    G.ForEachNeighborWarp(V, Lane, [&](uint32_t, bool Valid) {
      C += __popc(__ballot_sync(lvcu::kFullMask, Valid));
      return false;
    });
    if (Lane == 0)
      Out[V] = C;
  }
}

template <typename View>
__global__ void ViewNeighborsKernel(View G, uint32_t N, const unsigned long long *Off, uint32_t *Nbr) {
  const uint32_t Lane = lvcu::LaneId();
  const uint32_t LtMask = (1u << Lane) - 1u;
  for (uint32_t V = lvcu::WarpId(); V < N; V += lvcu::NumWarps()) {
    unsigned long long Pos = Off[V];
    G.ForEachNeighborWarp(V, Lane, [&](uint32_t U, bool Valid) {
      uint32_t Mask = __ballot_sync(lvcu::kFullMask, Valid);
      if (Valid)
        Nbr[Pos + __popc(Mask & LtMask)] = U;
      Pos += __popc(Mask);
      return false;
    });
  }
}

// Returns the number of vertices whose neighbor set differs from the reference.
template <typename View> uint64_t CheckAdjacency(View G, uint32_t N, const RefGraph &Ref) {
  std::vector<uint64_t> ROff;
  std::vector<uint32_t> RNbr;
  Ref.Adjacency(ROff, RNbr);

  uint32_t *Deg = nullptr;
  unsigned long long *Off = nullptr;
  LVCU_CHECK(cudaMalloc(&Deg, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
  LVCU_CHECK(cudaMalloc(&Off, sizeof(unsigned long long) * (N + 1)));
  ViewDegreeKernel<<<WarpGrid(N), kBlockSize>>>(G, N, Deg);
  LVCU_CHECK(cudaMemset(Off, 0, sizeof(unsigned long long)));
  thrust::inclusive_scan(thrust::device, Deg, Deg + N, Off + 1, thrust::plus<unsigned long long>());
  std::vector<unsigned long long> GOff(N + 1);
  LVCU_CHECK(cudaMemcpy(GOff.data(), Off, sizeof(unsigned long long) * (N + 1), cudaMemcpyDeviceToHost));

  uint32_t *Nbr = nullptr;
  LVCU_CHECK(cudaMalloc(&Nbr, sizeof(uint32_t) * std::max<unsigned long long>(GOff[N], 1)));
  ViewNeighborsKernel<<<WarpGrid(N), kBlockSize>>>(G, N, Off, Nbr);
  std::vector<uint32_t> GNbr(GOff[N]);
  LVCU_CHECK(cudaMemcpy(GNbr.data(), Nbr, sizeof(uint32_t) * GOff[N], cudaMemcpyDeviceToHost));
  LVCU_CHECK(cudaFree(Nbr));
  LVCU_CHECK(cudaFree(Off));
  LVCU_CHECK(cudaFree(Deg));

  uint64_t Bad = 0;
  for (uint32_t V = 0; V < N; ++V) {
    auto B = GNbr.begin() + GOff[V], E = GNbr.begin() + GOff[V + 1];
    std::sort(B, E);
    bool Same = (GOff[V + 1] - GOff[V] == ROff[V + 1] - ROff[V]) && std::equal(B, E, RNbr.begin() + ROff[V]);
    if (!Same && Bad++ < 3)
      std::fprintf(stderr, "  adjacency mismatch at vertex %u: gpu %llu neighbors, reference %llu\n", V,
                   GOff[V + 1] - GOff[V], static_cast<unsigned long long>(ROff[V + 1] - ROff[V]));
  }
  return Bad;
}

} // namespace lvcc
