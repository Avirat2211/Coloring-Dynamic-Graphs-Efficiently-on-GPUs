// LVCU orchestration for Part 2. Same algorithm and per-batch call sequence as
// lvcu::LVCU (../lvcu/include/lvcu/LVCU.cuh, which stays untouched); this copy adds
// direct access to the device color array so compaction kernels can work on it.
//
// Per batch, the driver calls:
//   BeginBatch();
//   <remove deleted edges>   ProcessDeletions(...);   (optional in Part 2)
//   <add inserted edges>     ProcessInsertions(...);
//   Resolve();
//   <storage / color compaction>
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

// LVCU_CHECK, GpuTimer, WarpGrid, ThreadGrid, LVCUOptions and every LVCU kernel.
#include "lvcu/LVCU.cuh"

namespace lvcc {

using lvcu::ColorState;
using lvcu::GpuTimer;
using lvcu::kBlockSize;
using lvcu::LVCUOptions;
using lvcu::Queue;
using lvcu::ThreadGrid;
using lvcu::WarpGrid;

template <typename View> class LVCUEngine {
public:
  struct Stats {
    float Ms = 0.0f;
    uint32_t Rounds = 0;
  };

  LVCUEngine(View G, uint32_t N, LVCUOptions Opts = {}) : G(G), N(N), Opts(Opts) {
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

  ~LVCUEngine() {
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

  LVCUEngine(const LVCUEngine &) = delete;
  LVCUEngine &operator=(const LVCUEngine &) = delete;

  // Initial coloring from scratch (speculative greedy).
  Stats Static() {
    GpuTimer T;
    T.Begin();
    LVCU_CHECK(cudaMemset(S.Color, 0, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMemset(S.ColorPrev, 0xFF, sizeof(uint32_t) * N));
    lvcu::IotaKernel<<<ThreadGrid(N), kBlockSize>>>(QueueItems[Cur], N);
    SetSize(Cur, N);
    Stats R;
    R.Rounds = RunResolveLoop(/*ItrMax=*/0, /*Base=*/0);
    R.Ms = T.End();
    return R;
  }

  void BeginBatch() {
    BatchStamp = ++StampCounter;
    SetSize(Cur, 0);
    LVCU_CHECK(cudaMemset(S.Recolors, 0, sizeof(unsigned long long)));
  }

  float ProcessDeletions(const uint32_t *Src, const uint32_t *Dst, uint32_t NumEdges) {
    GpuTimer T;
    T.Begin();
    if (NumEdges)
      lvcu::ProcessDeletionsKernel<<<WarpGrid(NumEdges), kBlockSize>>>(G, Src, Dst, NumEdges, S, BatchStamp,
                                                                       Q(Cur));
    return T.End();
  }

  float ProcessInsertions(const uint32_t *Src, const uint32_t *Dst, uint32_t NumEdges) {
    GpuTimer T;
    T.Begin();
    if (NumEdges) {
      SetSize(Cand, 0);
      lvcu::FindInsertionConflictsKernel<<<ThreadGrid(NumEdges), kBlockSize>>>(Src, Dst, NumEdges, S,
                                                                               BatchStamp, Q(Cand));
      uint32_t NumCand = GetSize(Cand);
      if (NumCand)
        lvcu::RecolorKernel<<<WarpGrid(NumCand), kBlockSize>>>(G, QueueItems[Cand], NumCand, S,
                                                               Opts.PaletteBase, BatchStamp, Q(Cur));
    }
    return T.End();
  }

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

  unsigned long long Conflicts() {
    LVCU_CHECK(cudaMemset(Counter, 0, sizeof(unsigned long long)));
    lvcu::CountConflictsKernel<<<WarpGrid(N), kBlockSize>>>(G, N, S.Color, Counter);
    unsigned long long H = 0;
    LVCU_CHECK(cudaMemcpy(&H, Counter, sizeof(H), cudaMemcpyDeviceToHost));
    return H;
  }

  // Part 2 additions ---------------------------------------------------------------

  // The device color array (n entries), for compaction kernels.
  uint32_t *DeviceColors() { return S.Color; }

  // Forget every pending "previous color". Call after colors were changed outside
  // LVCU (compaction), so UpdateNeighbors never sees a label from before a relabel.
  void ResetPrev() { LVCU_CHECK(cudaMemset(S.ColorPrev, 0xFF, sizeof(uint32_t) * N)); }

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
      lvcu::ResolveConflictsKernel<<<WarpGrid(Size), kBlockSize>>>(G, QueueItems[Cur], Size, S, Base, Stamp,
                                                                   Q(Next));
      if (Rounds < ItrMax)
        lvcu::UpdateNeighborsKernel<<<WarpGrid(Size), kBlockSize>>>(G, QueueItems[Cur], Size, S, Stamp,
                                                                    Q(Next));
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

} // namespace lvcc
