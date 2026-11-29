// cuSTINGER (Green & Bader, HPEC'16; github.com/cuStinger/cuStinger @4da3e99f) as the
// LVCU graph storage. The library is used as is (plus patches/custinger.patch, which only
// compiles out a moderngpu test function).
//
// cuSTINGER design, in short: every vertex owns one contiguous edge array with spare room
// (initially 1.5x its degree), allocated by a host-side memory manager in large blocks.
//   - Deletion: sweep 1 scans the vertex's array for the edge (one 32-thread block per
//     update) and marks it; sweep 2 fills the hole with the vertex's last live entry
//     and decrements its degree. The adjacency stays compact.
//   - Insertion: sweep 1 appends where the array has room. The updates that did not fit
//     go back to the host, which allocates bigger arrays (1.5x) for those vertices,
//     copies the per-vertex table to the host and back, and moves the adjacencies;
//     sweep 2 then appends the rest. Duplicates inside the batch are removed.
// Reading a neighbor list chases pointers: graph -> vertex table -> adj[v] -> dst[].
#pragma once

#include <climits>
#include <cstdint>
#include <memory>
#include <vector>

#include "update.hpp" // must precede cuStinger.hpp (as in cuSTINGER's own sources)
#include "cuStinger.hpp"

namespace lvcu_custinger {

// Read-only warp view for the LVCU kernels (same interface as lvcu::MeerkatView).
// C is cuSTINGER's own device copy of the graph object; its vertex table is updated in
// place on reallocation, so the pointer stays valid (checked by --verify every batch).
struct CuStingerView {
  cuStinger *C;
  uint32_t N;

  template <typename F>
  __device__ __forceinline__ void ForEachNeighborWarp(uint32_t V, uint32_t Lane, F &&Fn) {
    cuStinger::cusVertexData *VD = C->dVD;
    const uint32_t Deg = static_cast<uint32_t>(VD->used[V]);
    const vertexId_t *Nb = VD->adj[V]->dst;
    for (uint32_t I = 0; I < Deg; I += 32) { // warp-uniform bounds
      const uint32_t P = I + Lane;
      const bool In = P < Deg;
      const uint32_t U = In ? static_cast<uint32_t>(Nb[P]) : DELETION_MARKER;
      if (Fn(U, In && U != DELETION_MARKER && U != V))
        break;
    }
  }

  __device__ __forceinline__ uint32_t Degree(uint32_t V) { return static_cast<uint32_t>(C->dVD->used[V]); }
};

class CuStingerGraph {
public:
  // Host CSR of both directions (cuSTINGER's initialization takes a host CSR).
  CuStingerGraph(uint32_t N, std::vector<length_t> &Off, std::vector<vertexId_t> &Adj) : N(N) {
    cuStingerInitConfig Init;
    Init.initState = eInitStateCSR;
    Init.maxNV = static_cast<int>(N) + 1;
    Init.useVWeight = false;
    Init.isSemantic = false;
    Init.useEWeight = false;
    Init.csrNV = static_cast<vertexId_t>(N);
    Init.csrNE = static_cast<length_t>(Adj.size());
    Init.csrOff = Off.data();
    Init.csrAdj = Adj.data();
    Init.csrVW = nullptr;
    Init.csrEW = nullptr;
    G.reset(new cuStinger(defaultInitAllocater, defaultUpdateAllocater));
    G->initializeCuStinger(Init);
  }
  ~CuStingerGraph() {
    Pending.reset();
    G->freecuStinger();
  }
  CuStingerGraph(const CuStingerGraph &) = delete;
  CuStingerGraph &operator=(const CuStingerGraph &) = delete;

  // Untimed: build cuSTINGER's batch object (host array + its own device copy), the
  // counterpart of uploading the batch in the other drivers. Both directions of every edge.
  void Prepare(const std::vector<uint32_t> &Src, const std::vector<uint32_t> &Dst) {
    Pending.reset();
    PendingCount = static_cast<uint32_t>(Src.size());
    if (!PendingCount)
      return;
    BatchUpdateData H(static_cast<length_t>(PendingCount), true);
    for (uint32_t I = 0; I < PendingCount; ++I) {
      H.getSrc()[I] = static_cast<vertexId_t>(Src[I]);
      H.getDst()[I] = static_cast<vertexId_t>(Dst[I]);
    }
    Pending.reset(new BatchUpdate(H));
  }

  // Timed: apply the prepared batch.
  void ApplyDeletions() {
    if (PendingCount)
      G->edgeDeletions(*Pending);
  }
  void ApplyInsertions() {
    if (!PendingCount)
      return;
    length_t Realloc = 0;
    G->edgeInsertions(*Pending, Realloc);
    Reallocated += static_cast<unsigned long long>(Realloc);
  }

  CuStingerView View() { return CuStingerView{G->devicePtr(), N}; }
  long long EdgesUsed() { return G->getNumberEdgesUsed(); }
  long long EdgesAllocated() { return G->getNumberEdgesAllocated(); }
  unsigned long long ReallocatedVertices() const { return Reallocated; }

private:
  uint32_t N;
  std::unique_ptr<cuStinger> G;
  std::unique_ptr<BatchUpdate> Pending;
  uint32_t PendingCount = 0;
  unsigned long long Reallocated = 0; // vertices moved to bigger arrays (all batches)
};

} // namespace lvcu_custinger
