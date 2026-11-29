// Loosely-maintained Vertex Color Update (LVCU), single GPU, on any graph view.
//
// Per batch, the driver calls (graph mutations happen in between, done by the driver
// with whatever storage it uses):
//   BeginBatch();
//   <remove deleted edges from the graph>   ProcessDeletions(...);
//   <add inserted edges to the graph>       ProcessInsertions(...);
//   Resolve(itrMax);
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

#include "lvcu/LVCUKernels.cuh"

#define LVCU_CHECK(call)                                                                       \
  do {                                                                                         \
    cudaError_t Err_ = (call);                                                                 \
    if (Err_ != cudaSuccess) {                                                                 \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(Err_), __FILE__,   \
                   __LINE__);                                                                  \
      std::exit(EXIT_FAILURE);                                                                 \
    }                                                                                          \
  } while (0)

namespace lvcu {

class GpuTimer {
public:
  GpuTimer() {
    LVCU_CHECK(cudaEventCreate(&Start));
    LVCU_CHECK(cudaEventCreate(&Stop));
  }
  ~GpuTimer() {
    cudaEventDestroy(Start);
    cudaEventDestroy(Stop);
  }
  void Begin() { LVCU_CHECK(cudaEventRecord(Start)); }
  float End() {
    LVCU_CHECK(cudaEventRecord(Stop));
    LVCU_CHECK(cudaEventSynchronize(Stop));
    LVCU_CHECK(cudaGetLastError());
    float Ms = 0.0f;
    LVCU_CHECK(cudaEventElapsedTime(&Ms, Start, Stop));
    return Ms;
  }

private:
  cudaEvent_t Start, Stop;
};

inline uint32_t WarpGrid(uint32_t Items) {
  uint64_t Blocks = (static_cast<uint64_t>(Items) + kWarpsPerBlock - 1) / kWarpsPerBlock;
  return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(Blocks, 1), 1u << 20));
}

inline uint32_t ThreadGrid(uint32_t Items) {
  uint64_t Blocks = (static_cast<uint64_t>(Items) + kBlockSize - 1) / kBlockSize;
  return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(Blocks, 1), 1u << 20));
}

struct LVCUOptions {
  uint32_t ItrMax = 0;      // rounds that also run UpdateNeighbors (0 = simple LVCU)
  uint32_t PaletteBase = 0; // first color of the SC' window (paper's j); 0 = first-fit
};

template <typename View> class LVCU {
public:
  struct Stats {
    float Ms = 0.0f;
    uint32_t Rounds = 0;
  };

  LVCU(View G, uint32_t N, LVCUOptions Opts = {}) : G(G), N(N), Opts(Opts) {
    LVCU_CHECK(cudaMalloc(&S.Color, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMalloc(&S.ColorPrev, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMalloc(&S.QueuedAt, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMalloc(&S.ClaimedAt, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMalloc(&S.CandAt, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMalloc(&S.Recolors, sizeof(unsigned long long)));
    LVCU_CHECK(cudaMemset(S.Color, 0, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMemset(S.ColorPrev, 0xFF, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMemset(S.QueuedAt, 0, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMemset(S.ClaimedAt, 0, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMemset(S.CandAt, 0, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMemset(S.Recolors, 0, sizeof(unsigned long long)));
    for (int I = 0; I < 3; ++I)
      LVCU_CHECK(cudaMalloc(&QueueItems[I], sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
    LVCU_CHECK(cudaMalloc(&QueueSizes, sizeof(uint32_t) * 3));
    LVCU_CHECK(cudaMemset(QueueSizes, 0, sizeof(uint32_t) * 3));
    LVCU_CHECK(cudaMalloc(&Counter, sizeof(unsigned long long)));
  }

  ~LVCU() {
    cudaFree(S.Color);
    cudaFree(S.ColorPrev);
    cudaFree(S.QueuedAt);
    cudaFree(S.ClaimedAt);
    cudaFree(S.CandAt);
    cudaFree(S.Recolors);
    for (int I = 0; I < 3; ++I)
      cudaFree(QueueItems[I]);
    cudaFree(QueueSizes);
    cudaFree(Counter);
  }

  LVCU(const LVCU &) = delete;
  LVCU &operator=(const LVCU &) = delete;

  // Initial coloring from scratch (speculative greedy): every vertex starts with color
  // 0 in the frontier and the conflict-resolution loop runs until no conflict is left.
  Stats Static() {
    GpuTimer T;
    T.Begin();
    LVCU_CHECK(cudaMemset(S.Color, 0, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMemset(S.ColorPrev, 0xFF, sizeof(uint32_t) * N));
    IotaKernel<<<ThreadGrid(N), kBlockSize>>>(QueueItems[Cur], N);
    SetSize(Cur, N);
    Stats R;
    R.Rounds = RunResolveLoop(/*ItrMax=*/0, /*Base=*/0);
    R.Ms = T.End();
    return R;
  }

  // Start a new batch of changes.
  void BeginBatch() {
    BatchStamp = ++StampCounter;
    SetSize(Cur, 0);
    LVCU_CHECK(cudaMemset(S.Recolors, 0, sizeof(unsigned long long)));
  }

  // Call after the deleted edges were removed from the graph. Src/Dst: device arrays,
  // each undirected edge once.
  float ProcessDeletions(const uint32_t *Src, const uint32_t *Dst, uint32_t NumEdges) {
    GpuTimer T;
    T.Begin();
    if (NumEdges)
      ProcessDeletionsKernel<<<WarpGrid(NumEdges), kBlockSize>>>(G, Src, Dst, NumEdges, S, BatchStamp,
                                                                 Q(Cur));
    return T.End();
  }

  // Call after the inserted edges were added to the graph.
  float ProcessInsertions(const uint32_t *Src, const uint32_t *Dst, uint32_t NumEdges) {
    GpuTimer T;
    T.Begin();
    if (NumEdges) {
      SetSize(Cand, 0);
      FindInsertionConflictsKernel<<<ThreadGrid(NumEdges), kBlockSize>>>(Src, Dst, NumEdges, S, BatchStamp,
                                                                         Q(Cand));
      uint32_t NumCand = GetSize(Cand);
      if (NumCand)
        RecolorKernel<<<WarpGrid(NumCand), kBlockSize>>>(G, QueueItems[Cand], NumCand, S, Opts.PaletteBase,
                                                         BatchStamp, Q(Cur));
    }
    return T.End();
  }

  // Iterative conflict resolution (Alg. 1 lines 5-11) over everything recolored so far.
  Stats Resolve() {
    GpuTimer T;
    T.Begin();
    Stats R;
    R.Rounds = RunResolveLoop(Opts.ItrMax, Opts.PaletteBase);
    R.Ms = T.End();
    return R;
  }

  unsigned long long RecolorsThisBatch() {
    unsigned long long H = 0;
    LVCU_CHECK(cudaMemcpy(&H, S.Recolors, sizeof(H), cudaMemcpyDeviceToHost));
    return H;
  }

  uint32_t NumColors() {
    if (N == 0)
      return 0;
    uint32_t Max = thrust::reduce(thrust::device, S.Color, S.Color + N, 0u, thrust::maximum<uint32_t>());
    return Max + 1;
  }

  std::vector<uint32_t> Colors() {
    std::vector<uint32_t> H(N);
    LVCU_CHECK(cudaMemcpy(H.data(), S.Color, sizeof(uint32_t) * N, cudaMemcpyDeviceToHost));
    return H;
  }

  // Conflicting edges, counted on the GPU through the view (full graph scan).
  unsigned long long Conflicts() {
    LVCU_CHECK(cudaMemset(Counter, 0, sizeof(unsigned long long)));
    CountConflictsKernel<<<WarpGrid(N), kBlockSize>>>(G, N, S.Color, Counter);
    unsigned long long H = 0;
    LVCU_CHECK(cudaMemcpy(&H, Counter, sizeof(H), cudaMemcpyDeviceToHost));
    return H;
  }

  // Per-vertex degree as seen by the graph storage (to cross-check it).
  std::vector<uint32_t> Degrees() {
    uint32_t *D = nullptr;
    LVCU_CHECK(cudaMalloc(&D, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
    DegreesKernel<<<ThreadGrid(N), kBlockSize>>>(G, N, D);
    std::vector<uint32_t> H(N);
    LVCU_CHECK(cudaMemcpy(H.data(), D, sizeof(uint32_t) * N, cudaMemcpyDeviceToHost));
    LVCU_CHECK(cudaFree(D));
    return H;
  }

private:
  enum { QA = 0, QB = 1 };

  Queue Q(int I) { return Queue{QueueItems[I], QueueSizes + I}; }
  void SetSize(int I, uint32_t V) {
    LVCU_CHECK(cudaMemcpy(QueueSizes + I, &V, sizeof(uint32_t), cudaMemcpyHostToDevice));
  }
  uint32_t GetSize(int I) {
    uint32_t V = 0;
    LVCU_CHECK(cudaMemcpy(&V, QueueSizes + I, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return V;
  }

  uint32_t RunResolveLoop(uint32_t ItrMax, uint32_t Base) {
    uint32_t Rounds = 0;
    uint32_t Size = GetSize(Cur);
    while (Size > 0) {
      uint32_t Stamp = ++StampCounter;
      SetSize(Next, 0);
      ResolveConflictsKernel<<<WarpGrid(Size), kBlockSize>>>(G, QueueItems[Cur], Size, S, Base, Stamp,
                                                             Q(Next));
      if (Rounds < ItrMax)
        UpdateNeighborsKernel<<<WarpGrid(Size), kBlockSize>>>(G, QueueItems[Cur], Size, S, Stamp, Q(Next));
      Size = GetSize(Next);
      std::swap(Cur, Next);
      ++Rounds;
    }
    return Rounds;
  }

  View G;
  uint32_t N;
  LVCUOptions Opts;
  ColorState S{};
  uint32_t *QueueItems[3] = {nullptr, nullptr, nullptr};
  uint32_t *QueueSizes = nullptr;
  unsigned long long *Counter = nullptr;
  int Cur = QA, Next = QB;
  static constexpr int Cand = 2;
  uint32_t StampCounter = 0;
  uint32_t BatchStamp = 0;
};

} // namespace lvcu
