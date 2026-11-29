// Shared host-side pieces of the experiment driver (no CUDA library headers here, so every
// backend translation unit can include it).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "lvcu/HostUtils.h"
#include "lvcu/LVCU.cuh"

namespace xe {

enum class Mode { Lvcu, Recompute };
enum class Kernels { Warp, Thread };

struct Args {
  std::string GraphPath, BatchPrefix;
  uint32_t NumBatches = 0;
  lvcu::LVCUOptions Opts;
  Mode RunMode = Mode::Lvcu;
  Kernels Map = Kernels::Warp;
  uint32_t ScanEvery = 0; // 0 = no neighbor-scan benchmark
  bool Verify = false;
  bool CompareStatic = false;
  // backend-specific
  std::string CsrUpdate = "merge"; // csr: merge | rebuild
  bool Um = false, Prefetch = false; // csr: cudaMallocManaged (+ prefetch)
  bool Dedup = false;                // hornet: removeGraphDuplicates on insert
};

// Device copy of [U;V] -> [V;U] (both directions), as in the Part 1 driver.
struct DeviceEdges {
  uint32_t *Src = nullptr, *Dst = nullptr;
  uint32_t Count = 0; // undirected edges; arrays hold 2*Count entries
  std::vector<uint32_t> HSrc, HDst; // host copy (cuSTINGER takes host batches)
  void Upload(const std::vector<uint32_t> &U, const std::vector<uint32_t> &V) {
    Free();
    Count = static_cast<uint32_t>(U.size());
    if (!Count)
      return;
    lvcu::Symmetrize(U, V, HSrc, HDst);
    LVCU_CHECK(cudaMalloc(&Src, sizeof(uint32_t) * HSrc.size()));
    LVCU_CHECK(cudaMalloc(&Dst, sizeof(uint32_t) * HDst.size()));
    LVCU_CHECK(cudaMemcpy(Src, HSrc.data(), sizeof(uint32_t) * HSrc.size(), cudaMemcpyHostToDevice));
    LVCU_CHECK(cudaMemcpy(Dst, HDst.data(), sizeof(uint32_t) * HDst.size(), cudaMemcpyHostToDevice));
  }
  void Free() {
    cudaFree(Src);
    cudaFree(Dst);
    Src = Dst = nullptr;
    Count = 0;
    HSrc.clear();
    HDst.clear();
  }
  DeviceEdges() = default;
  DeviceEdges(const DeviceEdges &) = delete;
  DeviceEdges &operator=(const DeviceEdges &) = delete;
  ~DeviceEdges() { Free(); }
};

inline double GpuUsedMiB() {
  size_t Free = 0, Total = 0;
  LVCU_CHECK(cudaMemGetInfo(&Free, &Total));
  return static_cast<double>(Total - Free) / (1024.0 * 1024.0);
}

// Host CSR of both directions (Hornet and cuSTINGER initialize from one).
template <typename OffT, typename AdjT>
void HostCsr(const lvcu::EdgeList &EL, std::vector<OffT> &Off, std::vector<AdjT> &Adj) {
  const uint32_t N = EL.N;
  Off.assign(N + 1, 0);
  Adj.assign(2 * EL.U.size(), 0);
  for (size_t I = 0; I < EL.U.size(); ++I) {
    ++Off[EL.U[I] + 1];
    ++Off[EL.V[I] + 1];
  }
  for (uint32_t V = 0; V < N; ++V)
    Off[V + 1] += Off[V];
  std::vector<OffT> Pos(Off.begin(), Off.end() - 1);
  for (size_t I = 0; I < EL.U.size(); ++I) {
    Adj[Pos[EL.U[I]]++] = static_cast<AdjT>(EL.V[I]);
    Adj[Pos[EL.V[I]]++] = static_cast<AdjT>(EL.U[I]);
  }
}

} // namespace xe
