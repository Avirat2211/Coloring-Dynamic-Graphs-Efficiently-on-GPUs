// Color compaction: reduce the number of colors in use without breaking properness.
//
// Run() does three steps on the device color array:
//   1. Relabel: renumber the colors in use to 0..d-1, keeping their order. O(n + P).
//   2. Class sweep: for every color class c from the highest down to 1, move each
//      vertex of the class to its smallest free color if that is below c. One kernel
//      launch per class. A class is an independent set and nothing outside it changes
//      during its launch, so moving the whole class in parallel cannot create a
//      conflict, and no resolve loop is needed. Colors only go down.
//   3. Relabel again, so afterwards max color + 1 == number of colors in use.
//
// The driver can instead compact by recoloring the whole graph from scratch (LVCU's
// Static()); Snapshot()/CountChanged() measure stability the same way for both modes.
#pragma once

#include <cstdint>
#include <vector>

#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include "lvcc/LVCUEngine.cuh"

namespace lvcc {

struct ColorSummary {
  uint32_t MaxPlusOne = 0; // highest color + 1
  uint32_t Distinct = 0;   // colors actually in use
};

struct ColorCompactionResult {
  float Ms = 0.0f;
  ColorSummary Before, After;
  unsigned long long Moves = 0;     // class-sweep recolors (the partition changed)
  unsigned long long Relabeled = 0; // label changes from the two relabel passes
  unsigned long long Changed = 0;   // vertices whose color differs afterwards (any mode)
  uint32_t ClassLaunches = 0;
};

__device__ __forceinline__ uint32_t WarpSumU32(uint32_t X) {
#pragma unroll
  for (int Off = 16; Off > 0; Off >>= 1)
    X += __shfl_xor_sync(0xFFFFFFFFu, X, Off);
  return X;
}

__global__ void MarkUsedColorsKernel(const uint32_t *Color, uint32_t N, uint32_t *Used) {
  for (uint32_t V = blockIdx.x * blockDim.x + threadIdx.x; V < N; V += gridDim.x * blockDim.x)
    Used[Color[V]] = 1u;
}

// No thread returns early, so all 32 lanes reach the final warp reduction.
__global__ void RemapColorsKernel(uint32_t *Color, uint32_t N, const uint32_t *NewId,
                                  unsigned long long *Changed) {
  uint32_t Local = 0;
  for (uint32_t V = blockIdx.x * blockDim.x + threadIdx.x; V < N; V += gridDim.x * blockDim.x) {
    uint32_t C = Color[V], NC = NewId[C];
    if (NC != C) {
      Color[V] = NC;
      ++Local;
    }
  }
  Local = WarpSumU32(Local);
  if ((threadIdx.x & 31u) == 0 && Local)
    atomicAdd(Changed, static_cast<unsigned long long>(Local));
}

// One warp per vertex of color class C (Items). Moves V to its smallest free color if
// that is below C.
template <typename View>
__global__ void SweepClassKernel(View G, const uint32_t *Items, uint32_t Count, uint32_t *Color, uint32_t C,
                                 unsigned long long *Moves) {
  const uint32_t Lane = lvcu::LaneId();
  uint32_t Local = 0;
  for (uint32_t I = lvcu::WarpId(); I < Count; I += lvcu::NumWarps()) {
    uint32_t V = Items[I];
    uint32_t M = lvcu::MinAvailableColor(G, V, Lane, Color, 0);
    if (Lane == 0 && M < C) {
      Color[V] = M;
      ++Local;
    }
    __syncwarp();
  }
  if (Lane == 0 && Local)
    atomicAdd(Moves, static_cast<unsigned long long>(Local));
}

__global__ void CountChangedKernel(const uint32_t *A, const uint32_t *B, uint32_t N, unsigned long long *Count) {
  uint32_t Local = 0;
  for (uint32_t V = blockIdx.x * blockDim.x + threadIdx.x; V < N; V += gridDim.x * blockDim.x)
    Local += (A[V] != B[V]);
  Local = WarpSumU32(Local);
  if ((threadIdx.x & 31u) == 0 && Local)
    atomicAdd(Count, static_cast<unsigned long long>(Local));
}

template <typename View> class ColorCompactor {
public:
  ColorCompactor(View G, uint32_t N) : G(G), N(N) {
    LVCU_CHECK(cudaMalloc(&SortKeys, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
    LVCU_CHECK(cudaMalloc(&SortVals, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
    LVCU_CHECK(cudaMalloc(&Prev, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
    LVCU_CHECK(cudaMalloc(&Counter, sizeof(unsigned long long)));
  }

  ~ColorCompactor() {
    cudaFree(SortKeys);
    cudaFree(SortVals);
    cudaFree(Prev);
    cudaFree(Counter);
    FreePalette();
  }

  ColorCompactor(const ColorCompactor &) = delete;
  ColorCompactor &operator=(const ColorCompactor &) = delete;

  // Highest color + 1 and colors in use, computed on the GPU. O(n + P).
  ColorSummary Summarize(const uint32_t *Color) {
    ColorSummary R;
    if (N == 0)
      return R;
    uint32_t Max = thrust::reduce(thrust::device, Color, Color + N, 0u, thrust::maximum<uint32_t>());
    R.MaxPlusOne = Max + 1;
    EnsurePalette(R.MaxPlusOne);
    LVCU_CHECK(cudaMemset(Used, 0, sizeof(uint32_t) * R.MaxPlusOne));
    MarkUsedColorsKernel<<<ThreadGrid(N), kBlockSize>>>(Color, N, Used);
    R.Distinct = thrust::reduce(thrust::device, Used, Used + R.MaxPlusOne, 0u);
    return R;
  }

  // Remember the current colors; CountChanged() later compares against them.
  void Snapshot(const uint32_t *Color) {
    LVCU_CHECK(cudaMemcpy(Prev, Color, sizeof(uint32_t) * N, cudaMemcpyDeviceToDevice));
  }

  unsigned long long CountChanged(const uint32_t *Color) {
    LVCU_CHECK(cudaMemset(Counter, 0, sizeof(unsigned long long)));
    CountChangedKernel<<<ThreadGrid(N), kBlockSize>>>(Prev, Color, N, Counter);
    return ReadCounter();
  }

  ColorCompactionResult Run(uint32_t *Color) {
    ColorCompactionResult R;
    R.Before = Summarize(Color);
    if (N == 0)
      return R;
    GpuTimer T;
    T.Begin();
    R.Relabeled += Relabel(Color, R.Before.MaxPlusOne);
    uint32_t P = R.Before.Distinct; // colors are now 0..P-1
    R.Moves = Sweep(Color, P, R.ClassLaunches);
    R.Relabeled += Relabel(Color, P);
    R.Ms = T.End();
    R.After = Summarize(Color);
    return R;
  }

private:
  // Order-preserving renumbering of the colors in use; all colors must be < P.
  unsigned long long Relabel(uint32_t *Color, uint32_t P) {
    EnsurePalette(P);
    LVCU_CHECK(cudaMemset(Used, 0, sizeof(uint32_t) * P));
    MarkUsedColorsKernel<<<ThreadGrid(N), kBlockSize>>>(Color, N, Used);
    thrust::exclusive_scan(thrust::device, Used, Used + P, NewId);
    LVCU_CHECK(cudaMemset(Counter, 0, sizeof(unsigned long long)));
    RemapColorsKernel<<<ThreadGrid(N), kBlockSize>>>(Color, N, NewId, Counter);
    return ReadCounter();
  }

  // Top-down class sweep over colors P-1..1 (colors must be < P).
  unsigned long long Sweep(uint32_t *Color, uint32_t P, uint32_t &Launches) {
    // Bucket the vertices by color: sort (color, vertex) pairs, then find where each
    // class starts.
    LVCU_CHECK(cudaMemcpy(SortKeys, Color, sizeof(uint32_t) * N, cudaMemcpyDeviceToDevice));
    thrust::sequence(thrust::device, SortVals, SortVals + N, 0u);
    thrust::sort_by_key(thrust::device, SortKeys, SortKeys + N, SortVals);
    thrust::lower_bound(thrust::device, SortKeys, SortKeys + N, thrust::counting_iterator<uint32_t>(0),
                        thrust::counting_iterator<uint32_t>(P + 1), Offsets);
    std::vector<uint32_t> Off(P + 1);
    LVCU_CHECK(cudaMemcpy(Off.data(), Offsets, sizeof(uint32_t) * (P + 1), cudaMemcpyDeviceToHost));

    LVCU_CHECK(cudaMemset(Counter, 0, sizeof(unsigned long long)));
    for (uint32_t C = P; C-- > 1;) {
      uint32_t Count = Off[C + 1] - Off[C];
      if (!Count)
        continue;
      SweepClassKernel<<<WarpGrid(Count), kBlockSize>>>(G, SortVals + Off[C], Count, Color, C, Counter);
      ++Launches;
    }
    return ReadCounter();
  }

  void EnsurePalette(uint32_t P) {
    if (P <= Cap)
      return;
    FreePalette();
    Cap = std::max<uint32_t>(P, 2 * Cap);
    LVCU_CHECK(cudaMalloc(&Used, sizeof(uint32_t) * Cap));
    LVCU_CHECK(cudaMalloc(&NewId, sizeof(uint32_t) * Cap));
    LVCU_CHECK(cudaMalloc(&Offsets, sizeof(uint32_t) * (Cap + 1)));
  }

  void FreePalette() {
    cudaFree(Used);
    cudaFree(NewId);
    cudaFree(Offsets);
    Used = NewId = Offsets = nullptr;
    Cap = 0;
  }

  unsigned long long ReadCounter() {
    unsigned long long H = 0;
    LVCU_CHECK(cudaMemcpy(&H, Counter, sizeof(H), cudaMemcpyDeviceToHost));
    return H;
  }

  View G;
  uint32_t N;
  uint32_t *SortKeys = nullptr, *SortVals = nullptr, *Prev = nullptr;
  uint32_t *Used = nullptr, *NewId = nullptr, *Offsets = nullptr;
  uint32_t Cap = 0;
  unsigned long long *Counter = nullptr;
};

} // namespace lvcc
