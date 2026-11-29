// Per-vertex storage compaction for the Meerkat slab-hash adjacency.
//
// Meerkat deletes an edge by overwriting its slot with TOMBSTONE_KEY and inserts only
// into EMPTY_KEY slots, so a deleted slot is never reused and a vertex's slab chains
// only grow. This file compacts single vertices in place, between batches, using only
// Meerkat's public device API (the Meerkat source is not modified):
//
//   * For every bucket of the vertex, walk its chain once and pack the live keys to the
//     front (in place: the write position never passes the read position).
//   * Clear the rest of the last used slab to EMPTY_KEY and cut the chain after it.
//   * Reset every chain slab after it to 0xFF and return it to the slab allocator.
//     Insert assumes freshly allocated slabs are all 0xFF, as the pool is at start.
//
// Invariant kept: inside a chain, EMPTY slots come only after all live keys. Insert
// stops at the first EMPTY slot and treats that as "the key is not further down".
// Keys never change bucket, so Meerkat's per-bucket counters stay valid.
// Head slabs are one cudaMalloc array owned by Meerkat and cannot be freed; packing a
// head slab still turns its tombstones into reusable EMPTY slots.
//
// Which vertices are compacted (checked only at endpoints of deleted edges, since only
// a deletion can make a vertex qualify):
//   dead-half  deletions at v since its last compaction >= current degree of v,
//              i.e. at least half of the slots v has used are tombstones
//   deg-half   degree of v <= half of its highest degree since its last compaction
//   all        every vertex, every batch (stress test)
// With deletions only the two rules coincide. Under mixed updates, deg-half can stay
// silent while dead slots pile up, because inserts never reuse tombstones.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>

#include "lvcc/LVCUEngine.cuh"

namespace lvcc {

enum class StorageTrigger { None, DeadHalf, DegHalf, All };

inline StorageTrigger ParseStorageTrigger(const std::string &S) {
  if (S == "none")
    return StorageTrigger::None;
  if (S == "dead-half")
    return StorageTrigger::DeadHalf;
  if (S == "deg-half")
    return StorageTrigger::DegHalf;
  if (S == "all")
    return StorageTrigger::All;
  throw std::invalid_argument("unknown storage trigger '" + S + "'");
}

inline const char *StorageTriggerName(StorageTrigger T) {
  switch (T) {
  case StorageTrigger::None:
    return "none";
  case StorageTrigger::DeadHalf:
    return "dead-half";
  case StorageTrigger::DegHalf:
    return "deg-half";
  case StorageTrigger::All:
    return "all";
  }
  return "?";
}

// Totals from a full walk over every slab of every vertex.
struct StorageStats {
  unsigned long long HeadSlabs = 0;  // head slabs in use (sum of bucket counts)
  unsigned long long ChainSlabs = 0; // overflow slabs reachable from some bucket
  unsigned long long Live = 0;       // directed adjacency entries (2m)
  unsigned long long Tombstones = 0;
  unsigned long long DegreeMismatches = 0; // vertices whose live count != degree counter
  unsigned long long PoolUsed = 0;         // slabs marked allocated in the pool bitmaps
};

struct StorageCompactionResult {
  float Ms = 0.0f;
  uint32_t Vertices = 0;                    // vertices whose chains were packed
  uint32_t Shrunk = 0;                      // vertices rebuilt with fewer buckets
  unsigned long long BucketsDropped = 0;    // head slabs no longer scanned
  unsigned long long SlabsFreed = 0;        // chain slabs returned to the pool
  unsigned long long TombstonesRemoved = 0;
  unsigned long long DegreeMismatches = 0;  // must stay 0
};

// Device counters for the compaction kernels.
struct CompactCounters {
  unsigned long long SlabsFreed;
  unsigned long long Tombstones;
  unsigned long long Mismatches;
  unsigned long long BucketsDropped;
};

// Pointer to lane L of a slab: the head slab of bucket B, or a pool slab at Addr.
template <typename View>
__device__ __forceinline__ uint32_t *SlabLanePtr(typename View::EdgeHashContext &H, uint32_t B, uint32_t Addr,
                                                 uint32_t L) {
  return (Addr == View::SlabInfoT::A_INDEX_POINTER) ? H.getPointerFromBucket(B, L) : H.getPointerFromSlab(Addr, L);
}

// Return a slab to the allocator by clearing its bit in the memory block's bitmap.
// Meerkat's own SlabAllocContext::freeUntouched (slab_alloc.cuh) computes the mask as
// ~((1 << unit) & 0x1F), which is all ones for unit >= 5, so it frees nothing for
// ~99.5% of slabs. This is the intended bit clear: warpAllocate encodes the unit as
// (bitmap word << 5) | bit. The slab must already be reset to 0xFF.
template <typename AllocCtxT> __device__ __forceinline__ void FreeSlab(AllocCtxT &AC, uint32_t Addr) {
  uint32_t Unit = AC.getMemUnitIndex(Addr);
  uint32_t *Bits = AC.getPointerForBitmap(AC.getSuperBlockIndex(Addr), AC.getMemBlockIndex(Addr));
  atomicAnd(Bits + (Unit >> 5), ~(1u << (Unit & 31u)));
}

__global__ void CountDeadKernel(const uint32_t *Src, uint32_t Count, uint32_t *Dead) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x)
    atomicAdd(Dead + Src[I], 1u);
}

template <typename View>
__global__ void RaiseDegRefKernel(View G, const uint32_t *Src, uint32_t Count, uint32_t *DegRef) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x) {
    uint32_t V = Src[I];
    atomicMax(DegRef + V, G.Degree(V));
  }
}

template <typename View> __global__ void InitDegRefKernel(View G, uint32_t N, uint32_t *DegRef) {
  for (uint32_t V = blockIdx.x * blockDim.x + threadIdx.x; V < N; V += gridDim.x * blockDim.x)
    DegRef[V] = G.Degree(V);
}

template <typename View>
__global__ void SelectCandidatesKernel(View G, StorageTrigger Mode, const uint32_t *Src, uint32_t Count,
                                       const uint32_t *Dead, const uint32_t *DegRef, uint32_t *Flags,
                                       uint32_t Stamp, Queue Out) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x) {
    uint32_t V = Src[I];
    uint32_t D = G.Degree(V);
    bool Take = (Mode == StorageTrigger::DeadHalf) ? (Dead[V] > 0 && Dead[V] >= D)
                                                   : (DegRef[V] > 0 && 2ull * D <= DegRef[V]);
    if (Take)
      lvcu::Enqueue(V, Flags, Stamp, Out);
  }
}

// One warp per vertex: pack every bucket chain of V and free the slabs it no longer needs.
template <typename View>
__global__ void CompactVerticesKernel(View G, const uint32_t *Items, uint32_t Count, uint32_t *Dead,
                                      uint32_t *DegRef, CompactCounters *Ctr) {
  using SlabInfoT = typename View::SlabInfoT;
  constexpr uint32_t A = SlabInfoT::A_INDEX_POINTER;
  constexpr uint32_t End = SlabInfoT::EMPTY_INDEX_POINTER;
  constexpr uint32_t NextLane = SlabInfoT::NEXT_PTR_LANE; // 31; lanes 0..30 hold keys
  constexpr uint32_t KeysPerSlab = 31;
  const uint32_t Lane = lvcu::LaneId();
  const uint32_t LtMask = (1u << Lane) - 1u;

  for (uint32_t I = lvcu::WarpId(); I < Count; I += lvcu::NumWarps()) {
    const uint32_t V = Items[I];
    auto &H = G.Ctx.GetEdgeHashCtxts()[V];
    const uint32_t NumBuckets = H.getNumBuckets();
    unsigned long long LiveTotal = 0, Freed = 0, Tomb = 0;

    for (uint32_t B = 0; B < NumBuckets; ++B) {
      // Pass 1: stream the live keys to the front of the chain.
      uint32_t RAddr = A, WAddr = A, WFill = 0, Live = 0;
      while (RAddr != End) {
        uint32_t Data = *SlabLanePtr<View>(H, B, RAddr, Lane);
        uint32_t Next = __shfl_sync(lvcu::kFullMask, Data, NextLane);
        bool IsKey = Lane < KeysPerSlab;
        bool IsLive = IsKey && Data != EMPTY_KEY && Data != TOMBSTONE_KEY;
        Tomb += __popc(__ballot_sync(lvcu::kFullMask, IsKey && Data == TOMBSTONE_KEY));
        uint32_t LiveMask = __ballot_sync(lvcu::kFullMask, IsLive);
        uint32_t NLive = __popc(LiveMask);
        if (NLive) {
          // Writes go to slab W and, if they overflow it, to the slab after W. Both are at
          // or before the slab just read (already in registers), and lane 31 (the next
          // pointer) is never written in this pass, so reading it here is safe.
          uint32_t WNext = (WFill + NLive >= KeysPerSlab) ? *SlabLanePtr<View>(H, B, WAddr, NextLane) : End;
          if (IsLive) {
            uint32_t Pos = WFill + __popc(LiveMask & LtMask);
            uint32_t *Dst = (Pos < KeysPerSlab) ? SlabLanePtr<View>(H, B, WAddr, Pos)
                                                : SlabLanePtr<View>(H, B, WNext, Pos - KeysPerSlab);
            *Dst = Data;
          }
          __syncwarp();
          WFill += NLive;
          if (WFill >= KeysPerSlab) {
            WAddr = WNext;
            WFill -= KeysPerSlab;
          }
          Live += NLive;
        }
        RAddr = Next;
      }

      // Pass 2: clear the tail of the last used slab, cut the chain, free the rest.
      const uint32_t UsedSlabs = Live == 0 ? 1u : (Live + KeysPerSlab - 1) / KeysPerSlab;
      const uint32_t TailFill = Live - KeysPerSlab * (UsedSlabs - 1);
      uint32_t Addr = A;
      for (uint32_t S = 0; Addr != End; ++S) {
        uint32_t NextAddr = *SlabLanePtr<View>(H, B, Addr, NextLane);
        __syncwarp();
        if (S + 1 == UsedSlabs) {
          if (Lane >= TailFill)
            *SlabLanePtr<View>(H, B, Addr, Lane) = (Lane == NextLane) ? End : EMPTY_KEY;
        } else if (S + 1 > UsedSlabs) {
          *SlabLanePtr<View>(H, B, Addr, Lane) = 0xFFFFFFFFu;
          __syncwarp();
          if (Lane == 0) {
            __threadfence();
            FreeSlab(H.getAllocatorContext(), Addr);
          }
          ++Freed;
        }
        __syncwarp();
        Addr = NextAddr;
      }
      LiveTotal += Live;
    }

    if (Lane == 0) {
      uint32_t D = G.Degree(V);
      if (LiveTotal != D)
        atomicAdd(&Ctr->Mismatches, 1ull);
      if (Freed)
        atomicAdd(&Ctr->SlabsFreed, Freed);
      if (Tomb)
        atomicAdd(&Ctr->Tombstones, Tomb);
      Dead[V] = 0;
      DegRef[V] = D;
    }
    __syncwarp();
  }
}

// One warp per vertex: count head/chain slabs, live keys and tombstones; optionally
// write the live count per vertex (a degree computed from the slabs themselves).
template <typename View>
__global__ void StorageScanKernel(View G, uint32_t N, StorageStats *Out, uint32_t *ScanDeg) {
  using SlabInfoT = typename View::SlabInfoT;
  constexpr uint32_t A = SlabInfoT::A_INDEX_POINTER;
  constexpr uint32_t End = SlabInfoT::EMPTY_INDEX_POINTER;
  const uint32_t Lane = lvcu::LaneId();
  unsigned long long Heads = 0, Chains = 0, Live = 0, Tomb = 0, Mismatch = 0;
  for (uint32_t V = lvcu::WarpId(); V < N; V += lvcu::NumWarps()) {
    auto &H = G.Ctx.GetEdgeHashCtxts()[V];
    const uint32_t NumBuckets = H.getNumBuckets();
    unsigned long long VLive = 0;
    for (uint32_t B = 0; B < NumBuckets; ++B) {
      for (uint32_t Addr = A; Addr != End;) {
        uint32_t Data = *SlabLanePtr<View>(H, B, Addr, Lane);
        bool IsKey = Lane < 31;
        VLive += __popc(__ballot_sync(lvcu::kFullMask, IsKey && Data != EMPTY_KEY && Data != TOMBSTONE_KEY));
        Tomb += __popc(__ballot_sync(lvcu::kFullMask, IsKey && Data == TOMBSTONE_KEY));
        (Addr == A ? Heads : Chains) += 1;
        Addr = __shfl_sync(lvcu::kFullMask, Data, 31);
      }
    }
    Live += VLive;
    if (Lane == 0) {
      if (ScanDeg)
        ScanDeg[V] = static_cast<uint32_t>(VLive);
      Mismatch += (VLive != G.Degree(V));
    }
  }
  if (Lane == 0) {
    atomicAdd(&Out->HeadSlabs, Heads);
    atomicAdd(&Out->ChainSlabs, Chains);
    atomicAdd(&Out->Live, Live);
    atomicAdd(&Out->Tombstones, Tomb);
    atomicAdd(&Out->DegreeMismatches, Mismatch);
  }
}

// Slabs marked allocated across every bitmap of the slab pool (one thread per word).
template <typename View> __global__ void PoolUsedKernel(View G, unsigned long long *Out) {
  using AllocCtxT = typename decltype(View::Ctx)::EdgeDynAllocCtxt;
  constexpr uint32_t MemBlocks = AllocCtxT::MemoryBlocksPerSuperBlock;
  constexpr uint32_t Words = AllocCtxT::NumberOfSuperBlocks * MemBlocks * 32u;
  auto &AC = G.Ctx.GetEdgeDynAllocCtxt();
  unsigned long long C = 0;
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Words; I += gridDim.x * blockDim.x)
    C += __popc(AC.getPointerForBitmap(I / (MemBlocks * 32u), (I / 32u) % MemBlocks)[I % 32u]);
#pragma unroll
  for (int Off = 16; Off > 0; Off >>= 1)
    C += __shfl_xor_sync(0xFFFFFFFFu, C, Off);
  if ((threadIdx.x & 31u) == 0 && C)
    atomicAdd(Out, C);
}

// ---- Level 2 (--shrink-buckets): rebuild a vertex with fewer buckets -------------
//
// Meerkat fixes a vertex's bucket count at build time from its initial degree, and a
// neighbor scan reads every head slab. For a vertex whose degree fell a lot, level 1
// cannot shorten that scan. Level 2 picks k = max(1, ceil(deg / (32 * load factor)))
// buckets (Meerkat's own sizing rule) and, if k is smaller than the current count:
//   1. copies the vertex's live keys out,
//   2. resets all its slabs (chains go back to the pool, head slabs become empty) and
//      zeroes its degree and per-bucket counters,
//   3. rewrites its slab-hash context with k buckets (initParameters, host side; the
//      hash coefficients and head-slab pointer are kept),
//   4. re-inserts the keys with Meerkat's own InsertEdges, which restores the counters.
// Head slabs k..old-1 stay allocated (they are part of one cudaMalloc array) but are
// never read again.

template <typename View>
__global__ void PickShrinkKernel(View G, const uint32_t *Items, uint32_t Count, double LoadFactor, uint32_t *OutItems,
                                 uint32_t *OutK, uint32_t *OutDeg, uint32_t *OutSize, CompactCounters *Ctr) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x) {
    uint32_t V = Items[I];
    uint32_t B = G.Ctx.GetEdgeHashCtxts()[V].getNumBuckets();
    uint32_t D = G.Degree(V);
    uint32_t K = static_cast<uint32_t>(ceil(static_cast<double>(D) / (32.0 * LoadFactor)));
    K = K == 0 ? 1u : K;
    if (K < B) {
      uint32_t Idx = atomicAdd(OutSize, 1u);
      OutItems[Idx] = V;
      OutK[Idx] = K;
      OutDeg[Idx] = D;
      atomicAdd(&Ctr->BucketsDropped, static_cast<unsigned long long>(B - K));
    }
  }
}

template <typename View>
__global__ void GatherKeysKernel(View G, const uint32_t *Items, uint32_t Count, const unsigned long long *Off,
                                 uint32_t *KeySrc, uint32_t *KeyDst, CompactCounters *Ctr) {
  using SlabInfoT = typename View::SlabInfoT;
  constexpr uint32_t A = SlabInfoT::A_INDEX_POINTER;
  constexpr uint32_t End = SlabInfoT::EMPTY_INDEX_POINTER;
  const uint32_t Lane = lvcu::LaneId();
  const uint32_t LtMask = (1u << Lane) - 1u;
  for (uint32_t I = lvcu::WarpId(); I < Count; I += lvcu::NumWarps()) {
    const uint32_t V = Items[I];
    auto &H = G.Ctx.GetEdgeHashCtxts()[V];
    const uint32_t NumBuckets = H.getNumBuckets();
    unsigned long long Pos = Off[I];
    for (uint32_t B = 0; B < NumBuckets; ++B) {
      for (uint32_t Addr = A; Addr != End;) {
        uint32_t Data = *SlabLanePtr<View>(H, B, Addr, Lane);
        bool IsLive = Lane < 31 && Data != EMPTY_KEY && Data != TOMBSTONE_KEY;
        uint32_t Mask = __ballot_sync(lvcu::kFullMask, IsLive);
        if (IsLive) {
          unsigned long long P = Pos + __popc(Mask & LtMask);
          if (P < Off[I + 1]) {
            KeySrc[P] = V;
            KeyDst[P] = Data;
          }
        }
        Pos += __popc(Mask);
        Addr = __shfl_sync(lvcu::kFullMask, Data, 31);
      }
    }
    if (Lane == 0 && Pos != Off[I + 1])
      atomicAdd(&Ctr->Mismatches, 1ull);
  }
}

template <typename View>
__global__ void ResetVerticesKernel(View G, const uint32_t *Items, uint32_t Count, CompactCounters *Ctr) {
  using SlabInfoT = typename View::SlabInfoT;
  constexpr uint32_t A = SlabInfoT::A_INDEX_POINTER;
  constexpr uint32_t End = SlabInfoT::EMPTY_INDEX_POINTER;
  const uint32_t Lane = lvcu::LaneId();
  for (uint32_t I = lvcu::WarpId(); I < Count; I += lvcu::NumWarps()) {
    const uint32_t V = Items[I];
    auto &H = G.Ctx.GetEdgeHashCtxts()[V];
    const uint32_t NumBuckets = H.getNumBuckets();
    const uint32_t BucketBase = G.Ctx.GetVertexBucketsOffsets()[V];
    unsigned long long Freed = 0;
    for (uint32_t B = 0; B < NumBuckets; ++B) {
      for (uint32_t Addr = A; Addr != End;) {
        uint32_t NextAddr = *SlabLanePtr<View>(H, B, Addr, SlabInfoT::NEXT_PTR_LANE);
        __syncwarp();
        *SlabLanePtr<View>(H, B, Addr, Lane) = 0xFFFFFFFFu;
        __syncwarp();
        if (Addr != A) {
          if (Lane == 0) {
            __threadfence();
            FreeSlab(H.getAllocatorContext(), Addr);
          }
          ++Freed;
        }
        Addr = NextAddr;
      }
      if (Lane == 0)
        G.Ctx.GetEdgesPerBucket()[BucketBase + B] = 0;
    }
    if (Lane == 0) {
      G.Ctx.GetVertexDegrees()[V] = 0;
      if (Freed)
        atomicAdd(&Ctr->SlabsFreed, Freed);
    }
    __syncwarp();
  }
}

template <typename View, typename CtxT>
__global__ void GatherContextsKernel(View G, const uint32_t *Items, uint32_t Count, CtxT *Out) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x)
    memcpy(Out + I, G.Ctx.GetEdgeHashCtxts() + Items[I], sizeof(CtxT));
}

template <typename View, typename CtxT>
__global__ void ScatterContextsKernel(View G, const uint32_t *Items, uint32_t Count, const CtxT *In) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x)
    memcpy(G.Ctx.GetEdgeHashCtxts() + Items[I], In + I, sizeof(CtxT));
}

template <typename View> class StorageCompactor {
public:
  StorageCompactor(View G, uint32_t N, StorageTrigger Mode, bool ShrinkBuckets, double LoadFactor)
      : G(G), N(N), Mode(Mode), ShrinkBuckets(ShrinkBuckets), LoadFactor(LoadFactor) {
    size_t Bytes = sizeof(uint32_t) * std::max<uint32_t>(N, 1);
    LVCU_CHECK(cudaMalloc(&Dead, Bytes));
    LVCU_CHECK(cudaMalloc(&DegRef, Bytes));
    LVCU_CHECK(cudaMalloc(&Flags, Bytes));
    LVCU_CHECK(cudaMalloc(&Items, Bytes));
    LVCU_CHECK(cudaMalloc(&Size, sizeof(uint32_t)));
    LVCU_CHECK(cudaMalloc(&Ctr, sizeof(CompactCounters)));
    LVCU_CHECK(cudaMalloc(&Stats, sizeof(StorageStats)));
    LVCU_CHECK(cudaMemset(Dead, 0, Bytes));
    LVCU_CHECK(cudaMemset(Flags, 0, Bytes));
    if (Enabled() && ShrinkBuckets) {
      LVCU_CHECK(cudaMalloc(&ShrinkItems, Bytes));
      LVCU_CHECK(cudaMalloc(&ShrinkK, Bytes));
      LVCU_CHECK(cudaMalloc(&ShrinkDeg, Bytes));
      LVCU_CHECK(cudaMalloc(&ShrinkOff, sizeof(unsigned long long) * (static_cast<size_t>(N) + 1)));
    }
    InitDegRefKernel<<<ThreadGrid(N), kBlockSize>>>(G, N, DegRef);
    LVCU_CHECK(cudaGetLastError());
  }

  ~StorageCompactor() {
    cudaFree(Dead);
    cudaFree(DegRef);
    cudaFree(Flags);
    cudaFree(Items);
    cudaFree(Size);
    cudaFree(Ctr);
    cudaFree(Stats);
    cudaFree(ShrinkItems);
    cudaFree(ShrinkK);
    cudaFree(ShrinkDeg);
    cudaFree(ShrinkOff);
  }

  StorageCompactor(const StorageCompactor &) = delete;
  StorageCompactor &operator=(const StorageCompactor &) = delete;

  bool Enabled() const { return Mode != StorageTrigger::None; }

  // Bookkeeping, O(batch). Src holds both directions of every changed edge (2*count).
  float OnDeletions(const uint32_t *Src, uint32_t Count2) {
    if (!Enabled() || !Count2)
      return 0.0f;
    GpuTimer T;
    T.Begin();
    CountDeadKernel<<<ThreadGrid(Count2), kBlockSize>>>(Src, Count2, Dead);
    return T.End();
  }

  float OnInsertions(const uint32_t *Src, uint32_t Count2) {
    if (!Enabled() || !Count2)
      return 0.0f;
    GpuTimer T;
    T.Begin();
    RaiseDegRefKernel<<<ThreadGrid(Count2), kBlockSize>>>(G, Src, Count2, DegRef);
    return T.End();
  }

  // Select qualifying vertices among this batch's deletion endpoints and compact them.
  // Graph is only used by level 2, to re-insert keys with Meerkat's InsertEdges.
  template <typename GraphT>
  StorageCompactionResult Compact(GraphT &Graph, const uint32_t *DelSrc, uint32_t DelCount2) {
    StorageCompactionResult R;
    if (!Enabled())
      return R;
    GpuTimer T;
    T.Begin();
    uint32_t NumItems = 0;
    if (Mode == StorageTrigger::All) {
      thrust::sequence(thrust::device, Items, Items + N, 0u);
      NumItems = N;
    } else if (DelCount2) {
      LVCU_CHECK(cudaMemset(Size, 0, sizeof(uint32_t)));
      SelectCandidatesKernel<<<ThreadGrid(DelCount2), kBlockSize>>>(G, Mode, DelSrc, DelCount2, Dead, DegRef,
                                                                     Flags, ++Stamp, Queue{Items, Size});
      LVCU_CHECK(cudaMemcpy(&NumItems, Size, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    CompactCounters H{};
    if (NumItems) {
      LVCU_CHECK(cudaMemset(Ctr, 0, sizeof(CompactCounters)));
      CompactVerticesKernel<<<WarpGrid(NumItems), kBlockSize>>>(G, Items, NumItems, Dead, DegRef, Ctr);
      if (ShrinkBuckets)
        R.Shrunk = Shrink(Graph, NumItems);
      LVCU_CHECK(cudaMemcpy(&H, Ctr, sizeof(H), cudaMemcpyDeviceToHost));
    }
    R.Ms = T.End();
    R.Vertices = NumItems;
    R.BucketsDropped = H.BucketsDropped;
    R.SlabsFreed = H.SlabsFreed;
    R.TombstonesRemoved = H.Tombstones;
    R.DegreeMismatches = H.Mismatches;
    return R;
  }

  // Full walk over all slabs (not timed; for statistics and verification).
  StorageStats Scan(uint32_t *ScanDegOut = nullptr) {
    LVCU_CHECK(cudaMemset(Stats, 0, sizeof(StorageStats)));
    StorageScanKernel<<<WarpGrid(N), kBlockSize>>>(G, N, Stats, ScanDegOut);
    PoolUsedKernel<<<1024, kBlockSize>>>(G, &Stats->PoolUsed);
    StorageStats H;
    LVCU_CHECK(cudaMemcpy(&H, Stats, sizeof(H), cudaMemcpyDeviceToHost));
    return H;
  }

private:
  // Level 2 on the first NumItems candidates (already packed by level 1).
  template <typename GraphT> uint32_t Shrink(GraphT &Graph, uint32_t NumItems) {
    using CtxT = typename View::EdgeHashContext;
    LVCU_CHECK(cudaMemset(Size, 0, sizeof(uint32_t)));
    PickShrinkKernel<<<ThreadGrid(NumItems), kBlockSize>>>(G, Items, NumItems, LoadFactor, ShrinkItems, ShrinkK,
                                                           ShrinkDeg, Size, Ctr);
    uint32_t NS = 0;
    LVCU_CHECK(cudaMemcpy(&NS, Size, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (!NS)
      return 0;

    // 1. Copy the live keys out (as directed edges V -> key).
    LVCU_CHECK(cudaMemset(ShrinkOff, 0, sizeof(unsigned long long)));
    thrust::inclusive_scan(thrust::device, ShrinkDeg, ShrinkDeg + NS, ShrinkOff + 1,
                           thrust::plus<unsigned long long>());
    unsigned long long Total = 0;
    LVCU_CHECK(cudaMemcpy(&Total, ShrinkOff + NS, sizeof(Total), cudaMemcpyDeviceToHost));
    uint32_t *KeySrc = nullptr, *KeyDst = nullptr;
    LVCU_CHECK(cudaMalloc(&KeySrc, sizeof(uint32_t) * std::max<unsigned long long>(Total, 1)));
    LVCU_CHECK(cudaMalloc(&KeyDst, sizeof(uint32_t) * std::max<unsigned long long>(Total, 1)));
    GatherKeysKernel<<<WarpGrid(NS), kBlockSize>>>(G, ShrinkItems, NS, ShrinkOff, KeySrc, KeyDst, Ctr);

    // 2. Reset the vertex's slabs and counters.
    ResetVerticesKernel<<<WarpGrid(NS), kBlockSize>>>(G, ShrinkItems, NS, Ctr);

    // 3. Rewrite each slab-hash context with the smaller bucket count.
    CtxT *DevCtx = nullptr;
    LVCU_CHECK(cudaMalloc(&DevCtx, sizeof(CtxT) * NS));
    GatherContextsKernel<<<ThreadGrid(NS), kBlockSize>>>(G, ShrinkItems, NS, DevCtx);
    std::vector<CtxT> HostCtx(NS);
    std::vector<uint32_t> HostK(NS);
    LVCU_CHECK(cudaMemcpy(HostCtx.data(), DevCtx, sizeof(CtxT) * NS, cudaMemcpyDeviceToHost));
    LVCU_CHECK(cudaMemcpy(HostK.data(), ShrinkK, sizeof(uint32_t) * NS, cudaMemcpyDeviceToHost));
    for (uint32_t I = 0; I < NS; ++I) {
      CtxT &C = HostCtx[I];
      auto AC = C.getAllocatorContext();
      C.initParameters(HostK[I], C.getHashX(), C.getHashY(), reinterpret_cast<int8_t *>(C.getDeviceTablePointer()),
                       &AC, C.getFirstUpdatedSlabPointer(), C.getFirstUpdatedLaneIdPointer(),
                       C.getIsSlablistUpdatedPointer());
    }
    LVCU_CHECK(cudaMemcpy(DevCtx, HostCtx.data(), sizeof(CtxT) * NS, cudaMemcpyHostToDevice));
    ScatterContextsKernel<<<ThreadGrid(NS), kBlockSize>>>(G, ShrinkItems, NS, DevCtx);

    // 4. Re-insert with Meerkat's own insert (restores degree and bucket counters).
    if (Total)
      Graph.InsertEdges(KeySrc, KeyDst, static_cast<uint32_t>(Total));
    LVCU_CHECK(cudaGetLastError());
    LVCU_CHECK(cudaFree(DevCtx));
    LVCU_CHECK(cudaFree(KeySrc));
    LVCU_CHECK(cudaFree(KeyDst));
    return NS;
  }

  View G;
  uint32_t N;
  StorageTrigger Mode;
  bool ShrinkBuckets;
  double LoadFactor;
  uint32_t *Dead = nullptr, *DegRef = nullptr, *Flags = nullptr, *Items = nullptr, *Size = nullptr;
  uint32_t *ShrinkItems = nullptr, *ShrinkK = nullptr, *ShrinkDeg = nullptr;
  unsigned long long *ShrinkOff = nullptr;
  CompactCounters *Ctr = nullptr;
  StorageStats *Stats = nullptr;
  uint32_t Stamp = 0;
};

} // namespace lvcc
