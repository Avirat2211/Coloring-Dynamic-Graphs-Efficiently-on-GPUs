// Dynamic CSR on the GPU: the storage the LVCU paper uses ("a modified CSR format"),
// updated once per batch so that LVCU always sees a compact, sorted CSR.
//
// Layout: Off[N+1] and Adj[M] (M = directed entries, both directions of every edge),
// every row sorted by neighbor id. Vertex ids must be < 2^31: the top bit of an Adj
// entry marks it as deleted.
//
// Per batch (same order as the Meerkat driver of Part 1):
//   ApplyDeletions   one thread per deleted entry binary-searches its row and sets the
//                    top bit (row order is kept, so other searches still work). O(b log d).
//                    The view skips marked entries, so ProcessDel sees the graph without
//                    the deleted edges, exactly as on Meerkat.
//   ApplyInsertions  builds the new compact CSR into the second buffer and swaps:
//     merge    (default, best case) sort the inserted entries, scan the new degrees, then
//              one warp per row copies its surviving entries and merges in its inserted
//              ones. O(m + b log b): every batch copies the whole graph once.
//     rebuild  (naive) expand the CSR to (row, col) keys, append the inserted keys,
//              radix-sort everything and rebuild the offsets: what handing the edge list
//              to a static library (e.g. Kokkos, the paper's baseline) costs.
//
// LVCU (../lvcu/include/lvcu/LVCU.cuh) keeps its view by value. Rebuilding moves the
// arrays, so the view holds a device pointer to a small descriptor {Off, Adj} that is
// rewritten after every rebuild.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include "lvcu/LVCU.cuh" // LVCU_CHECK, GpuTimer, WarpGrid, ThreadGrid, lane helpers

namespace lvcu_csr {

constexpr uint32_t kMark = 0x80000000u; // entry deleted in the current batch

struct CsrDesc {
  const uint32_t *Off;
  const uint32_t *Adj;
};

// Read-only warp view for the LVCU kernels (same interface as lvcu::MeerkatView).
struct CsrView {
  const CsrDesc *D; // device memory; rewritten by the host after every rebuild
  uint32_t N;

  template <typename F>
  __device__ __forceinline__ void ForEachNeighborWarp(uint32_t V, uint32_t Lane, F &&Fn) {
    const uint32_t *Off = D->Off, *Adj = D->Adj;
    const uint32_t B = Off[V], E = Off[V + 1];
    for (uint32_t I = B; I < E; I += 32) { // warp-uniform bounds
      const uint32_t P = I + Lane;
      const bool In = P < E;
      const uint32_t U = In ? Adj[P] : kMark;
      if (Fn(U, In && !(U & kMark) && U != V))
        break;
    }
  }

  // Exact once a batch is complete (marked entries are gone after ApplyInsertions).
  __device__ __forceinline__ uint32_t Degree(uint32_t V) { return D->Off[V + 1] - D->Off[V]; }
};

enum class UpdateMode { Merge, Rebuild };
enum class MemKind { Device, Managed };

struct CsrOptions {
  UpdateMode Mode = UpdateMode::Merge;
  MemKind Mem = MemKind::Device; // Managed = cudaMallocManaged for Off/Adj (as in the paper)
  bool Prefetch = false;         // with Managed: prefetch Off/Adj to the GPU after each rebuild
};

// Grow-only device buffer. Scratch is kept between batches, as a real implementation
// would, so no batch pays for cudaMalloc after the first.
template <typename T> class Buf {
public:
  Buf() = default;
  Buf(const Buf &) = delete;
  Buf &operator=(const Buf &) = delete;
  ~Buf() { cudaFree(P); }

  void Reserve(size_t Count, MemKind Kind = MemKind::Device, double Slack = 1.0) {
    if (Count <= Cap)
      return;
    size_t NewCap = std::max<size_t>(static_cast<size_t>(static_cast<double>(Count) * Slack), Count);
    T *Q = nullptr;
    if (Kind == MemKind::Managed)
      LVCU_CHECK(cudaMallocManaged(&Q, sizeof(T) * std::max<size_t>(NewCap, 1)));
    else
      LVCU_CHECK(cudaMalloc(&Q, sizeof(T) * std::max<size_t>(NewCap, 1)));
    LVCU_CHECK(cudaFree(P));
    P = Q;
    Cap = NewCap;
  }
  void Release() {
    LVCU_CHECK(cudaFree(P));
    P = nullptr;
    Cap = 0;
  }
  T *Get() const { return P; }
  size_t Bytes() const { return Cap * sizeof(T); }
  void Swap(Buf &O) {
    std::swap(P, O.P);
    std::swap(Cap, O.Cap);
  }

private:
  T *P = nullptr;
  size_t Cap = 0;
};

namespace kernels {

using lvcu::LaneId;
using lvcu::NumWarps;
using lvcu::WarpId;

__global__ void EdgesToKeys(const uint32_t *Src, const uint32_t *Dst, uint32_t Count, uint64_t *Keys) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x)
    Keys[I] = (static_cast<uint64_t>(Src[I]) << 32) | Dst[I];
}

// Old CSR -> (row, col) keys at the same positions; deleted entries get Marker, which
// sorts after every real key.
__global__ void ExpandRows(const uint32_t *Off, const uint32_t *Adj, uint32_t N, uint64_t Marker, uint64_t *Keys) {
  const uint32_t Lane = LaneId();
  for (uint32_t V = WarpId(); V < N; V += NumWarps()) {
    const uint32_t B = Off[V], E = Off[V + 1];
    for (uint32_t P = B + Lane; P < E; P += 32) {
      const uint32_t X = Adj[P];
      Keys[P] = (X & kMark) ? Marker : ((static_cast<uint64_t>(V) << 32) | X);
    }
  }
}

__global__ void KeysToCols(const uint64_t *Keys, uint32_t Count, uint32_t *Cols) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x)
    Cols[I] = static_cast<uint32_t>(Keys[I]);
}

// Off[r] = first index of row r in the sorted keys; every Off[0..N] is written once.
__global__ void OffsetsFromSortedKeys(const uint64_t *Keys, uint32_t M, uint32_t N, uint32_t *Off) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I <= M; I += gridDim.x * blockDim.x) {
    const int64_t Cur = (I < M) ? static_cast<int64_t>(Keys[I] >> 32) : static_cast<int64_t>(N);
    const int64_t Prev = (I == 0) ? -1 : static_cast<int64_t>(Keys[I - 1] >> 32);
    for (int64_t R = Prev + 1; R <= Cur; ++R)
      Off[R] = I;
  }
}

// One thread per deleted (directed) entry. Comparisons ignore the mark bit, so rows stay
// searchable while other threads mark entries.
__global__ void MarkDeletions(const uint32_t *Off, uint32_t *Adj, const uint32_t *Src, const uint32_t *Dst,
                              uint32_t Count, uint32_t *DelCnt, unsigned long long *Found) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x) {
    const uint32_t V = Src[I], X = Dst[I];
    uint32_t Lo = Off[V], Hi = Off[V + 1];
    while (Lo < Hi) { // first entry with col >= X
      const uint32_t Mid = Lo + (Hi - Lo) / 2;
      if ((Adj[Mid] & ~kMark) < X)
        Lo = Mid + 1;
      else
        Hi = Mid;
    }
    if (Lo < Off[V + 1] && (Adj[Lo] & ~kMark) == X) {
      const uint32_t Old = atomicOr(Adj + Lo, kMark);
      if (!(Old & kMark)) {
        atomicAdd(DelCnt + V, 1u);
        atomicAdd(Found, 1ull);
      }
    }
  }
}

__global__ void CountRows(const uint32_t *Src, uint32_t Count, uint32_t *Cnt) {
  for (uint32_t I = blockIdx.x * blockDim.x + threadIdx.x; I < Count; I += gridDim.x * blockDim.x)
    atomicAdd(Cnt + Src[I], 1u);
}

// NewDeg[v] for v < N; NewDeg[N] = 0 so an exclusive scan of N+1 items ends with the total.
__global__ void NewDegrees(const uint32_t *Off, const uint32_t *DelCnt, const uint32_t *InsCnt, uint32_t N,
                           uint32_t *NewDeg) {
  for (uint32_t V = blockIdx.x * blockDim.x + threadIdx.x; V <= N; V += gridDim.x * blockDim.x)
    NewDeg[V] = (V < N) ? (Off[V + 1] - Off[V] - DelCnt[V] + InsCnt[V]) : 0u;
}

// Number of entries of the sorted array A[0..Len) that are < X.
__device__ __forceinline__ uint32_t LowerBound(const uint32_t *A, uint32_t Len, uint32_t X) {
  uint32_t Lo = 0, Hi = Len;
  while (Lo < Hi) {
    const uint32_t Mid = Lo + (Hi - Lo) / 2;
    if (A[Mid] < X)
      Lo = Mid + 1;
    else
      Hi = Mid;
  }
  return Lo;
}

// Rows with no deletion and no insertion in this batch ("untouched", usually >90% of
// rows): plain shifted copy, load-balanced over entries. One block per 256 consecutive
// rows; each thread copies entries of the block's range and finds its row by a binary
// search over the block's offsets in shared memory.
constexpr uint32_t kCopyRows = 256;
__global__ void CopyUntouchedRows(const uint32_t *Off, const uint32_t *Adj, const uint32_t *NewOff,
                                  const uint32_t *DelCnt, const uint32_t *InsCnt, uint32_t N, uint32_t *AdjOut) {
  __shared__ uint32_t SOff[kCopyRows + 1];
  __shared__ uint32_t SNew[kCopyRows];
  __shared__ uint8_t STouched[kCopyRows];
  for (uint32_t V0 = blockIdx.x * kCopyRows; V0 < N; V0 += gridDim.x * kCopyRows) {
    const uint32_t Rows = min(kCopyRows, N - V0);
    __syncthreads();
    for (uint32_t T = threadIdx.x; T <= Rows; T += blockDim.x) {
      SOff[T] = Off[V0 + T];
      if (T < Rows) {
        SNew[T] = NewOff[V0 + T];
        STouched[T] = (DelCnt[V0 + T] | InsCnt[V0 + T]) != 0;
      }
    }
    __syncthreads();
    const uint32_t Begin = SOff[0], End = SOff[Rows];
    uint32_t R = 0; // row of the previous entry; entries only move forward
    for (uint32_t P = Begin + threadIdx.x; P < End; P += blockDim.x) {
      uint32_t Lo = R, Hi = Rows; // last row R with SOff[R] <= P
      while (Hi - Lo > 1) {
        const uint32_t Mid = (Lo + Hi) / 2;
        if (SOff[Mid] <= P)
          Lo = Mid;
        else
          Hi = Mid;
      }
      R = Lo;
      if (!STouched[R])
        AdjOut[SNew[R] + (P - SOff[R])] = Adj[P];
    }
  }
}

// List of rows with a deletion or an insertion in this batch (warp-aggregated append).
__global__ void CollectTouchedRows(const uint32_t *DelCnt, const uint32_t *InsCnt, uint32_t N, uint32_t *List,
                                   uint32_t *Count) {
  const uint32_t Lane = LaneId();
  for (uint32_t Base = (blockIdx.x * blockDim.x + threadIdx.x) & ~31u; Base < N; Base += gridDim.x * blockDim.x) {
    const uint32_t V = Base + Lane;
    const bool T = V < N && (DelCnt[V] | InsCnt[V]);
    const uint32_t Ballot = __ballot_sync(lvcu::kFullMask, T);
    if (!Ballot)
      continue;
    uint32_t Pos = 0;
    if (Lane == 0)
      Pos = atomicAdd(Count, static_cast<uint32_t>(__popc(Ballot)));
    Pos = __shfl_sync(lvcu::kFullMask, Pos, 0);
    if (T)
      List[Pos + __popc(Ballot & ((1u << Lane) - 1u))] = V;
  }
}

// One warp per touched row v. Out row = [NewOff[v], NewOff[v+1]).
//  1. Stream-compact the unmarked old entries to the front of the out row (order kept).
//  2. If v has inserted entries I (sorted): each lands at j + #{survivors < I[j]};
//     record those positions first (survivors not moved yet).
//  3. Move survivors right by #{I < s}, last 32-chunk first: a chunk only writes at or
//     right of its own start, and it reads all its values before writing, so no unread
//     survivor is overwritten.
//  4. Write the inserted entries at their recorded positions.
__global__ void MergeRows(const uint32_t *Off, const uint32_t *Adj, const uint32_t *NewOff, uint32_t *AdjOut,
                          const uint32_t *InsOff, const uint32_t *InsCol, uint32_t *InsPos, const uint32_t *Rows,
                          uint32_t NumRows) {
  const uint32_t Lane = LaneId();
  const uint32_t LtMask = (1u << Lane) - 1u;
  for (uint32_t RI = WarpId(); RI < NumRows; RI += NumWarps()) {
    const uint32_t V = Rows[RI];
    const uint32_t B = Off[V], E = Off[V + 1];
    const uint32_t Base = NewOff[V];
    uint32_t *Row = AdjOut + Base;
    uint32_t S = 0; // survivors written so far (warp-uniform)
    for (uint32_t I = B; I < E; I += 32) {
      const uint32_t P = I + Lane;
      const uint32_t X = (P < E) ? Adj[P] : kMark;
      const bool Keep = !(X & kMark);
      const uint32_t Ballot = __ballot_sync(lvcu::kFullMask, Keep);
      if (Keep)
        Row[S + __popc(Ballot & LtMask)] = X;
      S += __popc(Ballot);
    }
    const uint32_t IB = InsOff[V], K = InsOff[V + 1] - IB;
    if (K == 0)
      continue;
    __syncwarp();
    const uint32_t *Ins = InsCol + IB;
    for (uint32_t J = Lane; J < K; J += 32)
      InsPos[IB + J] = J + LowerBound(Row, S, Ins[J]);
    __syncwarp();
    if (S > 0) {
      for (int64_t C = static_cast<int64_t>((S - 1) & ~31u); C >= 0; C -= 32) {
        const uint32_t I = static_cast<uint32_t>(C) + Lane;
        uint32_t X = 0, Shift = 0;
        if (I < S) {
          X = Row[I];
          Shift = LowerBound(Ins, K, X);
        }
        __syncwarp();
        if (I < S && Shift)
          Row[I + Shift] = X;
        __syncwarp();
      }
    }
    for (uint32_t J = Lane; J < K; J += 32)
      Row[InsPos[IB + J]] = Ins[J];
  }
}

} // namespace kernels

class CsrGraph {
public:
  CsrGraph(uint32_t N, CsrOptions Opts = {}) : N(N), Opts(Opts) {
    if (N >= kMark) {
      std::fprintf(stderr, "CsrGraph: vertex ids must be < 2^31\n");
      std::exit(EXIT_FAILURE);
    }
    LVCU_CHECK(cudaMalloc(&DDesc, sizeof(CsrDesc)));
    LVCU_CHECK(cudaMalloc(&DFound, sizeof(unsigned long long)));
    LVCU_CHECK(cudaMalloc(&DTouched, sizeof(uint32_t)));
    for (auto *O : {&Off[0], &Off[1]})
      O->Reserve(N + 1, Opts.Mem);
    DelCnt.Reserve(N + 1);
    InsCnt.Reserve(N + 1);
    NewDeg.Reserve(N + 1);
    InsOff.Reserve(N + 1);
    LVCU_CHECK(cudaMemset(Off[Cur].Get(), 0, sizeof(uint32_t) * (N + 1)));
    LVCU_CHECK(cudaMemset(DelCnt.Get(), 0, sizeof(uint32_t) * (N + 1)));
    Publish();
  }
  ~CsrGraph() {
    cudaFree(DDesc);
    cudaFree(DFound);
    cudaFree(DTouched);
    cudaFree(Temp);
  }
  CsrGraph(const CsrGraph &) = delete;
  CsrGraph &operator=(const CsrGraph &) = delete;

  // Initial graph from device arrays holding both directions of every edge.
  void Build(const uint32_t *Src, const uint32_t *Dst, uint32_t Count) {
    Rebuild(Src, Dst, Count, /*HaveOld=*/false);
    if (Opts.Mode == UpdateMode::Merge) { // merge never sorts more than one batch again
      Keys[0].Release();
      Keys[1].Release();
      LVCU_CHECK(cudaFree(Temp));
      Temp = nullptr;
      TempBytes = 0;
    }
  }

  // Src/Dst: device arrays, both directions of every deleted edge.
  void ApplyDeletions(const uint32_t *Src, const uint32_t *Dst, uint32_t Count) {
    if (!Count)
      return;
    LVCU_CHECK(cudaMemset(DFound, 0, sizeof(unsigned long long)));
    kernels::MarkDeletions<<<lvcu::ThreadGrid(Count), lvcu::kBlockSize>>>(Off[Cur].Get(), Adj[Cur].Get(), Src, Dst,
                                                                           Count, DelCnt.Get(), DFound);
    unsigned long long F = 0;
    LVCU_CHECK(cudaMemcpy(&F, DFound, sizeof(F), cudaMemcpyDeviceToHost));
    Marked += F;
    Missing += Count - F;
  }

  // Always call once per batch (also with Count == 0): it removes the marked entries.
  void ApplyInsertions(const uint32_t *Src, const uint32_t *Dst, uint32_t Count) {
    if (!Count && !Marked)
      return;
    if (Opts.Mode == UpdateMode::Rebuild)
      Rebuild(Src, Dst, Count, /*HaveOld=*/true);
    else
      Merge(Src, Dst, Count);
  }

  CsrView View() const { return CsrView{DDesc, N}; }
  uint64_t NumEntries() const { return M; }
  unsigned long long MissingDeletes() const { return Missing; }
  // Bytes of the live structure (offsets + entries) and of everything allocated.
  size_t LiveBytes() const { return sizeof(uint32_t) * (static_cast<size_t>(N) + 1 + M); }
  size_t AllocatedBytes() const {
    return Off[0].Bytes() + Off[1].Bytes() + Adj[0].Bytes() + Adj[1].Bytes() + DelCnt.Bytes() + InsCnt.Bytes() +
           NewDeg.Bytes() + InsOff.Bytes() + Keys[0].Bytes() + Keys[1].Bytes() + InsCol.Bytes() + InsPos.Bytes() +
           TempBytes;
  }

private:
  void Publish() {
    CsrDesc H{Off[Cur].Get(), Adj[Cur].Get()};
    LVCU_CHECK(cudaMemcpy(DDesc, &H, sizeof(H), cudaMemcpyHostToDevice));
  }

  void Prefetch(uint64_t NewM) {
    if (Opts.Mem != MemKind::Managed || !Opts.Prefetch)
      return;
    cudaMemLocation Loc{};
    Loc.type = cudaMemLocationTypeDevice;
    Loc.id = 0;
    LVCU_CHECK(cudaMemPrefetchAsync(Off[Cur].Get(), sizeof(uint32_t) * (N + 1), Loc, 0));
    if (NewM)
      LVCU_CHECK(cudaMemPrefetchAsync(Adj[Cur].Get(), sizeof(uint32_t) * NewM, Loc, 0));
  }

  void EnsureTemp(size_t Bytes) {
    if (Bytes <= TempBytes)
      return;
    LVCU_CHECK(cudaFree(Temp));
    LVCU_CHECK(cudaMalloc(&Temp, Bytes));
    TempBytes = Bytes;
  }

  // Sort Count 64-bit keys from Keys[0] (result in Keys[0] afterwards). EndBit limits the
  // radix passes to the bits that are actually used.
  void SortKeys(uint64_t Count, int EndBit) {
    cub::DoubleBuffer<uint64_t> DB(Keys[0].Get(), Keys[1].Get());
    size_t Bytes = 0;
    LVCU_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, Bytes, DB, static_cast<int64_t>(Count), 0, EndBit));
    EnsureTemp(Bytes);
    LVCU_CHECK(cub::DeviceRadixSort::SortKeys(Temp, Bytes, DB, static_cast<int64_t>(Count), 0, EndBit));
    if (DB.Current() != Keys[0].Get())
      Keys[0].Swap(Keys[1]);
  }

  void ExclusiveScan(const uint32_t *In, uint32_t *Out, uint32_t Count) {
    size_t Bytes = 0;
    LVCU_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, Bytes, In, Out, Count));
    EnsureTemp(Bytes);
    LVCU_CHECK(cub::DeviceScan::ExclusiveSum(Temp, Bytes, In, Out, Count));
  }

  int RowBits() const { // bits needed for row ids up to N (the marker row)
    int B = 1;
    while ((1ull << B) <= N)
      ++B;
    return B;
  }

  void FinishBatch(uint64_t NewM) {
    M = NewM;
    Marked = 0;
    LVCU_CHECK(cudaMemset(DelCnt.Get(), 0, sizeof(uint32_t) * (N + 1)));
    Prefetch(NewM);
    Publish();
  }

  void Rebuild(const uint32_t *Src, const uint32_t *Dst, uint32_t Count, bool HaveOld) {
    const uint64_t Old = HaveOld ? M : 0;
    const uint64_t Total = Old + Count;
    const uint64_t NewM = Total - (HaveOld ? Marked : 0);
    if (NewM >= kMark) {
      std::fprintf(stderr, "CsrGraph: more than 2^31 entries\n");
      std::exit(EXIT_FAILURE);
    }
    Keys[0].Reserve(Total, MemKind::Device, 1.1);
    Keys[1].Reserve(Total, MemKind::Device, 1.1);
    if (Old)
      kernels::ExpandRows<<<lvcu::WarpGrid(N), lvcu::kBlockSize>>>(
          Off[Cur].Get(), Adj[Cur].Get(), N, static_cast<uint64_t>(N) << 32, Keys[0].Get());
    if (Count)
      kernels::EdgesToKeys<<<lvcu::ThreadGrid(Count), lvcu::kBlockSize>>>(Src, Dst, Count, Keys[0].Get() + Old);
    SortKeys(Total, 32 + RowBits());
    const int Nxt = 1 - Cur;
    Adj[Nxt].Reserve(NewM, Opts.Mem, 1.1);
    kernels::KeysToCols<<<lvcu::ThreadGrid(static_cast<uint32_t>(NewM)), lvcu::kBlockSize>>>(
        Keys[0].Get(), static_cast<uint32_t>(NewM), Adj[Nxt].Get());
    kernels::OffsetsFromSortedKeys<<<lvcu::ThreadGrid(static_cast<uint32_t>(NewM) + 1), lvcu::kBlockSize>>>(
        Keys[0].Get(), static_cast<uint32_t>(NewM), N, Off[Nxt].Get());
    Cur = Nxt;
    FinishBatch(NewM);
  }

  void Merge(const uint32_t *Src, const uint32_t *Dst, uint32_t Count) {
    // Inserted entries sorted by (row, col), and per-row counts and offsets.
    LVCU_CHECK(cudaMemset(InsCnt.Get(), 0, sizeof(uint32_t) * (N + 1)));
    if (Count) {
      Keys[0].Reserve(Count, MemKind::Device, 1.1);
      Keys[1].Reserve(Count, MemKind::Device, 1.1);
      InsCol.Reserve(Count, MemKind::Device, 1.1);
      InsPos.Reserve(Count, MemKind::Device, 1.1);
      kernels::EdgesToKeys<<<lvcu::ThreadGrid(Count), lvcu::kBlockSize>>>(Src, Dst, Count, Keys[0].Get());
      SortKeys(Count, 32 + RowBits());
      kernels::KeysToCols<<<lvcu::ThreadGrid(Count), lvcu::kBlockSize>>>(Keys[0].Get(), Count, InsCol.Get());
      kernels::CountRows<<<lvcu::ThreadGrid(Count), lvcu::kBlockSize>>>(Src, Count, InsCnt.Get());
    }
    ExclusiveScan(InsCnt.Get(), InsOff.Get(), N + 1); // InsCnt[N] == 0
    kernels::NewDegrees<<<lvcu::ThreadGrid(N + 1), lvcu::kBlockSize>>>(Off[Cur].Get(), DelCnt.Get(), InsCnt.Get(),
                                                                       N, NewDeg.Get());
    const int Nxt = 1 - Cur;
    ExclusiveScan(NewDeg.Get(), Off[Nxt].Get(), N + 1);
    uint32_t NewM = 0;
    LVCU_CHECK(cudaMemcpy(&NewM, Off[Nxt].Get() + N, sizeof(NewM), cudaMemcpyDeviceToHost));
    Adj[Nxt].Reserve(NewM, Opts.Mem, 1.1);
    LVCU_CHECK(cudaMemset(DTouched, 0, sizeof(uint32_t)));
    kernels::CollectTouchedRows<<<lvcu::ThreadGrid(N), lvcu::kBlockSize>>>(DelCnt.Get(), InsCnt.Get(), N,
                                                                           NewDeg.Get(), DTouched);
    uint32_t Touched = 0;
    LVCU_CHECK(cudaMemcpy(&Touched, DTouched, sizeof(Touched), cudaMemcpyDeviceToHost));
    const uint32_t CopyBlocks = static_cast<uint32_t>(
        std::min<uint64_t>((static_cast<uint64_t>(N) + kernels::kCopyRows - 1) / kernels::kCopyRows, 1u << 20));
    kernels::CopyUntouchedRows<<<std::max(CopyBlocks, 1u), kernels::kCopyRows>>>(
        Off[Cur].Get(), Adj[Cur].Get(), Off[Nxt].Get(), DelCnt.Get(), InsCnt.Get(), N, Adj[Nxt].Get());
    if (Touched)
      kernels::MergeRows<<<lvcu::WarpGrid(Touched), lvcu::kBlockSize>>>(Off[Cur].Get(), Adj[Cur].Get(),
                                                                        Off[Nxt].Get(), Adj[Nxt].Get(), InsOff.Get(),
                                                                        InsCol.Get(), InsPos.Get(), NewDeg.Get(),
                                                                        Touched);
    Cur = Nxt;
    FinishBatch(NewM);
  }

  uint32_t N;
  CsrOptions Opts;
  int Cur = 0;
  uint64_t M = 0;                   // directed entries in the current CSR
  unsigned long long Marked = 0;    // entries marked deleted in this batch
  unsigned long long Missing = 0;   // deletions of entries that did not exist (all batches)
  Buf<uint32_t> Off[2], Adj[2];     // double-buffered CSR
  Buf<uint32_t> DelCnt, InsCnt, NewDeg, InsOff; // NewDeg doubles as the touched-row list
  Buf<uint64_t> Keys[2];            // sort buffers
  Buf<uint32_t> InsCol, InsPos;     // merge: sorted inserted columns, their target positions
  CsrDesc *DDesc = nullptr;
  unsigned long long *DFound = nullptr;
  uint32_t *DTouched = nullptr;     // number of touched rows (merge)
  void *Temp = nullptr;             // cub temporary storage
  size_t TempBytes = 0;
};

} // namespace lvcu_csr
