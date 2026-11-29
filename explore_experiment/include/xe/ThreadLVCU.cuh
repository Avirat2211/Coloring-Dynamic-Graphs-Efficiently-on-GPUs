// E5: LVCU with the work mapping of the paper (Khanda et al., Sec. VI): "each changed edge
// is processed by each CUDA thread; whereas for conflict checking or neighbor update, each
// affected vertex is assigned to a single thread". Our main implementation
// (../lvcu/include/lvcu/LVCUKernels.cuh) gives every changed edge / affected vertex a
// whole warp that reads 32 neighbors at a time. Same algorithm otherwise: same state
// (lvcu::ColorState), same queues, same priority rule (lowest id keeps its color), same
// 32-bit SC' window, so colors and rounds are comparable.
//
// CSR only (the paper's storage): each thread walks its vertex's row sequentially.
// UpdateNeighbors (--itr-max > 0) is not implemented here.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

#include "lvcu/LVCU.cuh"
#include "lvcu_csr/CsrGraph.cuh"

namespace xe {

namespace tk {

using lvcu::ColorState;
using lvcu::Enqueue;
using lvcu::LoadColor;
using lvcu::Queue;

// Smallest color >= Base not used by a neighbor of V (window of 32, slides up).
__device__ __forceinline__ uint32_t ThreadMinAvailable(const lvcu_csr::CsrView &G, uint32_t V, const uint32_t *Color,
                                                       uint32_t Base) {
  const uint32_t *Off = G.D->Off, *Adj = G.D->Adj;
  const uint32_t B = Off[V], E = Off[V + 1];
  for (;; Base += 32) {
    uint32_t Bits = 0;
    for (uint32_t P = B; P < E; ++P) {
      const uint32_t U = Adj[P];
      if ((U & lvcu_csr::kMark) || U == V)
        continue;
      const uint32_t D = LoadColor(Color, U) - Base;
      if (D < 32u)
        Bits |= 1u << D;
    }
    if (Bits != 0xFFFFFFFFu)
      return Base + static_cast<uint32_t>(__ffs(~Bits) - 1);
  }
}

__device__ __forceinline__ bool ThreadColorUsed(const lvcu_csr::CsrView &G, uint32_t V, const uint32_t *Color,
                                                uint32_t C) {
  const uint32_t *Off = G.D->Off, *Adj = G.D->Adj;
  for (uint32_t P = Off[V], E = Off[V + 1]; P < E; ++P) {
    const uint32_t U = Adj[P];
    if (!(U & lvcu_csr::kMark) && U != V && LoadColor(Color, U) == C)
      return true;
  }
  return false;
}

__global__ void ProcessDeletionsThread(lvcu_csr::CsrView G, const uint32_t *Src, const uint32_t *Dst,
                                       uint32_t NumEdges, ColorState S, uint32_t Stamp, Queue Out) {
  for (uint32_t E = blockIdx.x * blockDim.x + threadIdx.x; E < NumEdges; E += gridDim.x * blockDim.x) {
    const uint32_t A = Src[E], B = Dst[E];
    if (A == B)
      continue;
    const uint32_t CA = LoadColor(S.Color, A), CB = LoadColor(S.Color, B);
    if (CA == CB)
      continue;
    const uint32_t Y = (CA > CB) ? A : B;
    const uint32_t CY = max(CA, CB), CZ = min(CA, CB);
    if (!ThreadColorUsed(G, Y, S.Color, CZ) && atomicExch(S.ClaimedAt + Y, Stamp) != Stamp) {
      S.ColorPrev[Y] = CY;
      S.Color[Y] = CZ;
      atomicAdd(S.Recolors, 1ull);
      Enqueue(Y, S.QueuedAt, Stamp, Out);
    }
  }
}

__global__ void RecolorThread(lvcu_csr::CsrView G, const uint32_t *Items, uint32_t NumItems, ColorState S,
                              uint32_t Base, uint32_t Stamp, Queue Out) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < NumItems; I += gridDim.x * blockDim.x) {
    const uint32_t V = Items[I];
    const uint32_t C = ThreadMinAvailable(G, V, S.Color, Base);
    const uint32_t Old = S.Color[V];
    if (Old != C) {
      S.ColorPrev[V] = Old;
      S.Color[V] = C;
      atomicAdd(S.Recolors, 1ull);
      Enqueue(V, S.QueuedAt, Stamp, Out);
    }
  }
}

__global__ void ResolveThread(lvcu_csr::CsrView G, const uint32_t *Items, uint32_t NumItems, ColorState S,
                              uint32_t Base, uint32_t Stamp, Queue Out) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < NumItems; I += gridDim.x * blockDim.x) {
    const uint32_t V = Items[I];
    const uint32_t CV = LoadColor(S.Color, V);
    const uint32_t *Off = G.D->Off, *Adj = G.D->Adj;
    bool LowerConflict = false;
    for (uint32_t P = Off[V], E = Off[V + 1]; P < E; ++P) {
      const uint32_t U = Adj[P];
      if ((U & lvcu_csr::kMark) || U == V || LoadColor(S.Color, U) != CV)
        continue;
      if (U > V)
        Enqueue(U, S.QueuedAt, Stamp, Out);
      else
        LowerConflict = true;
    }
    if (LowerConflict) {
      const uint32_t C = ThreadMinAvailable(G, V, S.Color, Base);
      if (C != CV) {
        S.ColorPrev[V] = CV;
        S.Color[V] = C;
        atomicAdd(S.Recolors, 1ull);
        Enqueue(V, S.QueuedAt, Stamp, Out);
      }
    }
  }
}

} // namespace tk

// Same public interface as lvcu::LVCU (so the driver is shared), thread-per-item kernels.
class ThreadLVCU {
public:
  using View = lvcu_csr::CsrView;
  struct Stats {
    float Ms = 0.0f;
    uint32_t Rounds = 0;
  };

  ThreadLVCU(View G, uint32_t N, lvcu::LVCUOptions Opts = {}) : G(G), N(N), Opts(Opts) {
    if (Opts.ItrMax) {
      std::fprintf(stderr, "--kernels thread does not implement --itr-max\n");
      std::exit(2);
    }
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
  ~ThreadLVCU() {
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
  ThreadLVCU(const ThreadLVCU &) = delete;
  ThreadLVCU &operator=(const ThreadLVCU &) = delete;

  Stats Static() {
    lvcu::GpuTimer T;
    T.Begin();
    LVCU_CHECK(cudaMemset(S.Color, 0, sizeof(uint32_t) * N));
    LVCU_CHECK(cudaMemset(S.ColorPrev, 0xFF, sizeof(uint32_t) * N));
    lvcu::IotaKernel<<<lvcu::ThreadGrid(N), lvcu::kBlockSize>>>(QueueItems[Cur], N);
    SetSize(Cur, N);
    Stats R;
    R.Rounds = Loop(0);
    R.Ms = T.End();
    return R;
  }
  void BeginBatch() {
    BatchStamp = ++StampCounter;
    SetSize(Cur, 0);
    LVCU_CHECK(cudaMemset(S.Recolors, 0, sizeof(unsigned long long)));
  }
  float ProcessDeletions(const uint32_t *Src, const uint32_t *Dst, uint32_t NumEdges) {
    lvcu::GpuTimer T;
    T.Begin();
    if (NumEdges)
      tk::ProcessDeletionsThread<<<lvcu::ThreadGrid(NumEdges), lvcu::kBlockSize>>>(G, Src, Dst, NumEdges, S,
                                                                                  BatchStamp, Q(Cur));
    return T.End();
  }
  float ProcessInsertions(const uint32_t *Src, const uint32_t *Dst, uint32_t NumEdges) {
    lvcu::GpuTimer T;
    T.Begin();
    if (NumEdges) {
      SetSize(Cand, 0);
      lvcu::FindInsertionConflictsKernel<<<lvcu::ThreadGrid(NumEdges), lvcu::kBlockSize>>>(Src, Dst, NumEdges, S,
                                                                                           BatchStamp, Q(Cand));
      const uint32_t NumCand = GetSize(Cand);
      if (NumCand)
        tk::RecolorThread<<<lvcu::ThreadGrid(NumCand), lvcu::kBlockSize>>>(G, QueueItems[Cand], NumCand, S,
                                                                           Opts.PaletteBase, BatchStamp, Q(Cur));
    }
    return T.End();
  }
  Stats Resolve() {
    lvcu::GpuTimer T;
    T.Begin();
    Stats R;
    R.Rounds = Loop(Opts.PaletteBase);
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
    return thrust::reduce(thrust::device, S.Color, S.Color + N, 0u, thrust::maximum<uint32_t>()) + 1;
  }
  std::vector<uint32_t> Colors() {
    std::vector<uint32_t> H(N);
    LVCU_CHECK(cudaMemcpy(H.data(), S.Color, sizeof(uint32_t) * N, cudaMemcpyDeviceToHost));
    return H;
  }
  unsigned long long Conflicts() {
    LVCU_CHECK(cudaMemset(Counter, 0, sizeof(unsigned long long)));
    lvcu::CountConflictsKernel<<<lvcu::WarpGrid(N), lvcu::kBlockSize>>>(G, N, S.Color, Counter);
    unsigned long long H = 0;
    LVCU_CHECK(cudaMemcpy(&H, Counter, sizeof(H), cudaMemcpyDeviceToHost));
    return H;
  }
  std::vector<uint32_t> Degrees() {
    uint32_t *D = nullptr;
    LVCU_CHECK(cudaMalloc(&D, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
    lvcu::DegreesKernel<<<lvcu::ThreadGrid(N), lvcu::kBlockSize>>>(G, N, D);
    std::vector<uint32_t> H(N);
    LVCU_CHECK(cudaMemcpy(H.data(), D, sizeof(uint32_t) * N, cudaMemcpyDeviceToHost));
    LVCU_CHECK(cudaFree(D));
    return H;
  }

private:
  lvcu::Queue Q(int I) { return lvcu::Queue{QueueItems[I], QueueSizes + I}; }
  void SetSize(int I, uint32_t V) {
    LVCU_CHECK(cudaMemcpy(QueueSizes + I, &V, sizeof(uint32_t), cudaMemcpyHostToDevice));
  }
  uint32_t GetSize(int I) {
    uint32_t V = 0;
    LVCU_CHECK(cudaMemcpy(&V, QueueSizes + I, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return V;
  }
  uint32_t Loop(uint32_t Base) {
    uint32_t Rounds = 0;
    uint32_t Size = GetSize(Cur);
    while (Size > 0) {
      const uint32_t Stamp = ++StampCounter;
      SetSize(Next, 0);
      tk::ResolveThread<<<lvcu::ThreadGrid(Size), lvcu::kBlockSize>>>(G, QueueItems[Cur], Size, S, Base, Stamp,
                                                                      Q(Next));
      Size = GetSize(Next);
      std::swap(Cur, Next);
      ++Rounds;
    }
    return Rounds;
  }

  View G;
  uint32_t N;
  lvcu::LVCUOptions Opts;
  lvcu::ColorState S{};
  uint32_t *QueueItems[3] = {nullptr, nullptr, nullptr};
  uint32_t *QueueSizes = nullptr;
  unsigned long long *Counter = nullptr;
  int Cur = 0, Next = 1;
  static constexpr int Cand = 2;
  uint32_t StampCounter = 0, BatchStamp = 0;
};

} // namespace xe
