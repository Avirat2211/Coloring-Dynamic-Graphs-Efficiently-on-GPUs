// LVCU kernels (Khanda et al., HiPC'22, Algorithm 1), written against a graph "view"
// (see MeerkatView.cuh) so the same kernels run on any adjacency storage.
//
// Work mapping: one warp per changed edge / per frontier vertex; the warp scans the
// vertex's neighbors cooperatively (one 32-wide chunk per step).
#pragma once

#include <cstdint>

namespace lvcu {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr uint32_t kNoColor = 0xFFFFFFFFu;
constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kWarpsPerBlock = kBlockSize / 32;

// Device-side algorithm state, passed by value to kernels.
struct ColorState {
  uint32_t *Color;     // current color of every vertex
  uint32_t *ColorPrev; // color before the last recolor (kNoColor = none pending)
  uint32_t *QueuedAt;  // stamp of the last push into a frontier queue (dedup)
  uint32_t *ClaimedAt; // stamp of the last ProcessDel recolor (one recolor per batch)
  uint32_t *CandAt;    // stamp of the last push into the insertion-candidate list
  unsigned long long *Recolors; // number of color changes (statistics)
};

struct Queue {
  uint32_t *Items;
  uint32_t *Size;
};

__device__ __forceinline__ uint32_t LaneId() { return threadIdx.x & 31u; }
__device__ __forceinline__ uint32_t WarpId() { return (blockIdx.x * blockDim.x + threadIdx.x) >> 5; }
__device__ __forceinline__ uint32_t NumWarps() { return (gridDim.x * blockDim.x) >> 5; }

// Colors change concurrently inside a kernel; read them from L2 (coherent) instead of
// a possibly stale L1 line. Stale values would only cost extra conflict rounds.
__device__ __forceinline__ uint32_t LoadColor(const uint32_t *Color, uint32_t V) {
  return __ldcg(Color + V);
}

__device__ __forceinline__ uint32_t WarpOr(uint32_t X) {
#pragma unroll
  for (int Off = 16; Off > 0; Off >>= 1)
    X |= __shfl_xor_sync(kFullMask, X, Off);
  return X;
}

__device__ __forceinline__ uint32_t WarpSum(uint32_t X) {
#pragma unroll
  for (int Off = 16; Off > 0; Off >>= 1)
    X += __shfl_xor_sync(kFullMask, X, Off);
  return X;
}

// Push V into Q at most once per stamp.
__device__ __forceinline__ void Enqueue(uint32_t V, uint32_t *Flags, uint32_t Stamp, Queue Q) {
  if (atomicExch(Flags + V, Stamp) != Stamp)
    Q.Items[atomicAdd(Q.Size, 1u)] = V;
}

// Smallest color >= Base not used by any neighbor of V. Each pass builds the paper's
// 32-bit partial saturation set SC'(V) for colors [Base, Base+32); if all 32 are used,
// the window slides up. Warp-collective; every lane gets the result.
template <typename View>
__device__ uint32_t MinAvailableColor(View &G, uint32_t V, uint32_t Lane, const uint32_t *Color,
                                      uint32_t Base) {
  for (;; Base += 32) {
    uint32_t Bits = 0;
    G.ForEachNeighborWarp(V, Lane, [&](uint32_t U, bool Valid) {
      if (Valid) {
        uint32_t Off = LoadColor(Color, U) - Base; // wraps to a huge value if below Base
        if (Off < 32u)
          Bits |= 1u << Off;
      }
      return false;
    });
    Bits = WarpOr(Bits);
    if (Bits != kFullMask)
      return Base + static_cast<uint32_t>(__ffs(~Bits) - 1);
  }
}

// True if some neighbor of V currently has color C. Warp-collective.
template <typename View>
__device__ bool ColorUsedByNeighbor(View &G, uint32_t V, uint32_t Lane, const uint32_t *Color,
                                    uint32_t C) {
  bool Used = false;
  G.ForEachNeighborWarp(V, Lane, [&](uint32_t U, bool Valid) {
    Used = __any_sync(kFullMask, Valid && LoadColor(Color, U) == C);
    return Used;
  });
  return Used;
}

// Alg. 1 lines 13-18. Run after the edges are removed from the graph.
// For a deleted edge (a,b), the endpoint y with the higher color takes the other
// endpoint's color z if no remaining neighbor of y uses it.
template <typename View>
__global__ void ProcessDeletionsKernel(View G, const uint32_t *Src, const uint32_t *Dst, uint32_t NumEdges,
                                       ColorState S, uint32_t Stamp, Queue Out) {
  const uint32_t Lane = LaneId();
  for (uint32_t E = WarpId(); E < NumEdges; E += NumWarps()) {
    uint32_t A = Src[E], B = Dst[E];
    if (A == B)
      continue;
    uint32_t CA = LoadColor(S.Color, A), CB = LoadColor(S.Color, B);
    if (CA == CB)
      continue; // only possible if the coloring was already improper
    uint32_t Y = (CA > CB) ? A : B;
    uint32_t CY = max(CA, CB), CZ = min(CA, CB);
    bool Used = ColorUsedByNeighbor(G, Y, Lane, S.Color, CZ);
    if (!Used && Lane == 0 && atomicExch(S.ClaimedAt + Y, Stamp) != Stamp) {
      S.ColorPrev[Y] = CY;
      S.Color[Y] = CZ;
      atomicAdd(S.Recolors, 1ull);
      Enqueue(Y, S.QueuedAt, Stamp, Out);
    }
    __syncwarp();
  }
}

// Alg. 1 lines 19-25, part 1: an inserted edge whose endpoints share a color marks
// the endpoint with the higher id for recoloring. One thread per edge.
__global__ void FindInsertionConflictsKernel(const uint32_t *Src, const uint32_t *Dst, uint32_t NumEdges,
                                             ColorState S, uint32_t Stamp, Queue Cand) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < NumEdges; I += gridDim.x * blockDim.x) {
    uint32_t A = Src[I], B = Dst[I];
    if (A != B && S.Color[A] == S.Color[B])
      Enqueue(max(A, B), S.CandAt, Stamp, Cand);
  }
}

// Alg. 1 lines 22-25, part 2: recolor each candidate with its min available color.
template <typename View>
__global__ void RecolorKernel(View G, const uint32_t *Items, uint32_t NumItems, ColorState S,
                              uint32_t Base, uint32_t Stamp, Queue Out) {
  const uint32_t Lane = LaneId();
  for (uint32_t I = WarpId(); I < NumItems; I += NumWarps()) {
    uint32_t V = Items[I];
    uint32_t C = MinAvailableColor(G, V, Lane, S.Color, Base);
    if (Lane == 0) {
      uint32_t Old = S.Color[V];
      if (Old != C) {
        S.ColorPrev[V] = Old;
        S.Color[V] = C;
        atomicAdd(S.Recolors, 1ull);
        Enqueue(V, S.QueuedAt, Stamp, Out);
      }
    }
    __syncwarp();
  }
}

// Alg. 1 lines 27-34 (CheckConflict). A frontier vertex V recolors itself if a neighbor
// with a LOWER id has the same color, so the lowest id of any conflict never moves and
// the loop converges (Theorem 1). A conflicting neighbor with a higher id is pushed to
// the next frontier so it is guaranteed to re-check itself.
template <typename View>
__global__ void ResolveConflictsKernel(View G, const uint32_t *Items, uint32_t NumItems, ColorState S,
                                       uint32_t Base, uint32_t Stamp, Queue Out) {
  const uint32_t Lane = LaneId();
  for (uint32_t I = WarpId(); I < NumItems; I += NumWarps()) {
    uint32_t V = Items[I];
    uint32_t CV = LoadColor(S.Color, V);
    bool LowerConflict = false;
    G.ForEachNeighborWarp(V, Lane, [&](uint32_t U, bool Valid) {
      bool Same = Valid && LoadColor(S.Color, U) == CV;
      if (Same && U > V)
        Enqueue(U, S.QueuedAt, Stamp, Out);
      LowerConflict |= __any_sync(kFullMask, Same && U < V);
      return false;
    });
    if (LowerConflict) {
      uint32_t C = MinAvailableColor(G, V, Lane, S.Color, Base);
      if (Lane == 0 && C != CV) {
        S.ColorPrev[V] = CV;
        S.Color[V] = C;
        atomicAdd(S.Recolors, 1ull);
        Enqueue(V, S.QueuedAt, Stamp, Out);
      }
    }
    __syncwarp();
  }
}

// Alg. 1 lines 36-43 (UpdateNeighbors, optional color-reduction step). V's previous
// color P was freed by its recolor; each neighbor U with color[U] > P takes P if no
// neighbor of U uses it. P is consumed so V does not hand it out again.
template <typename View>
__global__ void UpdateNeighborsKernel(View G, const uint32_t *Items, uint32_t NumItems, ColorState S,
                                      uint32_t Stamp, Queue Out) {
  const uint32_t Lane = LaneId();
  for (uint32_t I = WarpId(); I < NumItems; I += NumWarps()) {
    uint32_t V = Items[I];
    uint32_t P = S.ColorPrev[V];
    if (P == kNoColor)
      continue;
    G.ForEachNeighborWarp(V, Lane, [&](uint32_t U, bool Valid) {
      uint32_t Cand = __ballot_sync(kFullMask, Valid && P < LoadColor(S.Color, U));
      while (Cand) {
        uint32_t L = __ffs(Cand) - 1;
        Cand &= Cand - 1;
        uint32_t W = __shfl_sync(kFullMask, U, L);
        bool Used = ColorUsedByNeighbor(G, W, Lane, S.Color, P);
        if (Lane == 0 && !Used) {
          uint32_t CW = S.Color[W];
          if (P < CW) {
            S.ColorPrev[W] = CW;
            S.Color[W] = P;
            atomicAdd(S.Recolors, 1ull);
            Enqueue(W, S.QueuedAt, Stamp, Out);
          }
        }
        __syncwarp();
      }
      return false;
    });
    if (Lane == 0)
      S.ColorPrev[V] = kNoColor;
    __syncwarp();
  }
}

// Number of edges (counted once) whose endpoints share a color.
template <typename View>
__global__ void CountConflictsKernel(View G, uint32_t N, const uint32_t *Color, unsigned long long *Count) {
  const uint32_t Lane = LaneId();
  for (uint32_t V = WarpId(); V < N; V += NumWarps()) {
    uint32_t CV = Color[V];
    uint32_t Local = 0;
    G.ForEachNeighborWarp(V, Lane, [&](uint32_t U, bool Valid) {
      Local += (Valid && U > V && Color[U] == CV);
      return false;
    });
    Local = WarpSum(Local);
    if (Lane == 0 && Local)
      atomicAdd(Count, static_cast<unsigned long long>(Local));
  }
}

template <typename View> __global__ void DegreesKernel(View G, uint32_t N, uint32_t *Out) {
  for (uint32_t V = blockIdx.x * blockDim.x + threadIdx.x; V < N; V += gridDim.x * blockDim.x)
    Out[V] = G.Degree(V);
}

__global__ void IotaKernel(uint32_t *Out, uint32_t N) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < N; I += gridDim.x * blockDim.x)
    Out[I] = I;
}

} // namespace lvcu
