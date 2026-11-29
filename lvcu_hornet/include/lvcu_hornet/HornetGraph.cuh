// Hornet (Busato et al., HPEC'18; github.com/hornet-gt/hornet @2441ccab) as the LVCU
// graph storage. The library is used as is (plus the recorded CUDA 13 patch, see
// ../../patches/hornet.patch and HornetCompat.h).
//
// Hornet design, in short: every vertex owns one contiguous edge block whose capacity is
// a power of two, carved out of large "block arrays" managed on the GPU. A batch insert
// appends into the block, or moves the vertex to a block twice as large when it no longer
// fits; a batch erase overwrites deleted entries with the block's last entries (no
// tombstones) and moves the vertex to a smaller block once its degree drops to half the
// capacity. So the adjacency is always compact and contiguous, like a CSR row.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <Core/Hornet.cuh>

namespace lvcu_hornet {

using vid_t = int;
using HornetGPU = hornet::gpu::Hornet<vid_t>;
using HornetInitT = hornet::HornetInit<vid_t>;
using HornetDeviceT = typename HornetGPU::HornetDeviceT;
using UpdatePtr = hornet::BatchUpdatePtr<vid_t, hornet::EMPTY, hornet::DeviceType::DEVICE>;
using Update = hornet::gpu::BatchUpdate<vid_t>;

// Read-only warp view for the LVCU kernels (same interface as lvcu::MeerkatView).
// HornetDevice only points at the per-vertex arrays (degree, block pointer, offset,
// capacity), which Hornet allocates once for the fixed vertex count, so a copy taken at
// startup stays valid across updates (checked by --verify after every batch).
struct HornetView {
  HornetDeviceT H;
  uint32_t N;

  template <typename F>
  __device__ __forceinline__ void ForEachNeighborWarp(uint32_t V, uint32_t Lane, F &&Fn) {
    auto Vx = H.vertex(static_cast<vid_t>(V));
    const uint32_t Deg = static_cast<uint32_t>(Vx.degree());
    const vid_t *Nb = Vx.neighbor_ptr();
    for (uint32_t I = 0; I < Deg; I += 32) { // warp-uniform bounds
      const uint32_t P = I + Lane;
      const bool In = P < Deg;
      const uint32_t U = In ? static_cast<uint32_t>(Nb[P]) : 0u;
      if (Fn(U, In && U != V))
        break;
    }
  }

  __device__ __forceinline__ uint32_t Degree(uint32_t V) {
    return static_cast<uint32_t>(H.vertex(static_cast<vid_t>(V)).degree());
  }
};

class HornetGraph {
public:
  // Host CSR of both directions (Hornet's initialization API takes a host CSR).
  HornetGraph(uint32_t N, const std::vector<vid_t> &Off, const std::vector<vid_t> &Adj, bool DedupInsert)
      : N(N), Dedup(DedupInsert) {
    HornetInitT Init(static_cast<vid_t>(N), static_cast<int>(Adj.size()), Off.data(), Adj.data());
    G.reset(new HornetGPU(Init));
  }

  // Src/Dst: device arrays with both directions of every edge. Hornet copies the batch
  // into its own BatchUpdate buffers (one object, reused across batches), so the
  // caller's arrays are left unchanged for LVCU's ProcessDeletions/ProcessInsertions.
  void ApplyDeletions(const uint32_t *Src, const uint32_t *Dst, uint32_t Count) {
    if (!Count)
      return;
    Prepare(Src, Dst, Count);
    G->erase(*Batch, /*removeBatchDuplicates=*/false);
  }

  void ApplyInsertions(const uint32_t *Src, const uint32_t *Dst, uint32_t Count) {
    if (!Count)
      return;
    Prepare(Src, Dst, Count);
    G->insert(*Batch, /*removeBatchDuplicates=*/false, /*removeGraphDuplicates=*/Dedup);
  }

  HornetView View() { return HornetView{G->device(), N}; }
  long long NumEntries() const { return G->nE(); }

private:
  void Prepare(const uint32_t *Src, const uint32_t *Dst, uint32_t Count) {
    UpdatePtr P(static_cast<int>(Count), reinterpret_cast<vid_t *>(const_cast<uint32_t *>(Src)),
                reinterpret_cast<vid_t *>(const_cast<uint32_t *>(Dst)));
    if (!Batch)
      Batch.reset(new Update(P));
    else
      Batch->reset(P);
  }

  uint32_t N;
  bool Dedup;
  std::unique_ptr<HornetGPU> G;
  std::unique_ptr<Update> Batch;
};

} // namespace lvcu_hornet
