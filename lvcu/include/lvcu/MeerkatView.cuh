// Read-only, warp-cooperative access to a Meerkat (SlabGraph) adjacency.
//
// Every LVCU kernel reaches the graph only through a "view" with this interface:
//   ForEachNeighborWarp(v, lane, f)  -- all 32 lanes of a warp call it with the same v;
//                                       f(u, valid) is called on every lane for every
//                                       slab-sized chunk; return true (warp-uniformly)
//                                       from f to stop early.
//   Degree(v)                        -- current number of neighbors of v.
// Part 2 (CSR with deferred compaction) provides the same interface, so the LVCU
// kernels are shared and only the storage differs.
#pragma once

#include <cstdint>

#include "lvcu/MeerkatCompat.cuh" // must precede Meerkat headers
#include "Graph/SlabGraph.cuh"

namespace lvcu {

template <typename GraphContextT> struct MeerkatView {
  using EdgeHashContext = typename GraphContextT::EdgeHashContext;
  using SlabInfoT = typename GraphContextT::EdgeContainerPolicy::SlabInfoT;

  GraphContextT Ctx; // shallow copy of device pointers; valid while the graph lives
  uint32_t N;

  template <typename F>
  __device__ __forceinline__ void ForEachNeighborWarp(uint32_t V, uint32_t Lane, F &&Fn) {
    EdgeHashContext *Adj = Ctx.GetEdgeHashCtxts();
    auto It = Adj[V].Begin();
    auto Last = Adj[V].End();
    while (It != Last) {
      uint32_t U = *It.GetPointer(Lane);
      bool Valid = ((1u << Lane) & SlabInfoT::REGULAR_NODE_KEY_MASK) && U != EMPTY_KEY &&
                   U != TOMBSTONE_KEY && U != V;
      if (Fn(U, Valid))
        break;
      ++It;
    }
  }

  __device__ __forceinline__ uint32_t Degree(uint32_t V) { return Ctx.GetVertexDegrees()[V]; }
};

} // namespace lvcu
