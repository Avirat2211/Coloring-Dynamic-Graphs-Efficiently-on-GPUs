// Part 2: LVCU on the Meerkat dynamic graph, with color compaction and per-vertex
// storage compaction. With the defaults it runs exactly the Part 1 algorithm.
//
// usage: lvcu_compact <graph> <batch-prefix> <numBatches> [options]
//   --color-trigger T     none | every:K | maxdeg[:R] | avgdeg[:R]   (default none)
//                         maxdeg:0.5 = compact colors when the max degree halves
//   --color-compaction M  sweep (relabel + class sweep, default) | recolor (from scratch)
//   --no-process-del      skip LVCU's eager ProcessDel; lowering is left to compaction
//   --storage-trigger S   none | dead-half | deg-half | all          (default none)
//   --shrink-buckets      also rebuild compacted vertices with fewer buckets (level 2)
//   --storage-stats       walk all slabs after every batch (chain slabs, tombstones)
//   --itr-max K, --palette-base J, --load-factor F   as in Part 1
//   --verify              after every batch: no conflicts (host and GPU), Meerkat
//                         degrees match the host copy; with storage compaction also
//                         every neighbor set; after a color compaction, colors in use
//                         did not go up and max+1 == colors in use
//   --compare-static      at the end, recolor the final graph from scratch
//
// Output: '#' comment lines, then CSV with one row per batch (times in ms).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "lvcu/MeerkatCompat.cuh" // must precede Meerkat headers
#include "Graph/SlabGraph.cuh"
#include "lvcu/HostUtils.h"
#include "lvcu/MeerkatView.cuh"

#include "lvcc/ColorCompaction.cuh"
#include "lvcc/ColorTrigger.h"
#include "lvcc/GraphChecks.cuh"
#include "lvcc/LVCUEngine.cuh"
#include "lvcc/RefGraph.h"
#include "lvcc/StorageCompaction.cuh"

#ifndef LVCU_ALLOC_LOG_MEMBLOCKS
#define LVCU_ALLOC_LOG_MEMBLOCKS 9
#endif
#ifndef LVCU_ALLOC_SUPERBLOCKS
#define LVCU_ALLOC_SUPERBLOCKS 48
#endif

using AllocPolicy = FullAllocatorPolicy<LVCU_ALLOC_LOG_MEMBLOCKS, LVCU_ALLOC_SUPERBLOCKS, 1>;
using Allocator = typename AllocPolicy::DynamicAllocatorT;
using GraphT = DynGraph<UnweightedEdgePolicyT<AllocPolicy>>;
using ViewT = lvcu::MeerkatView<typename GraphT::GraphContextT>;

namespace {

struct Args {
  std::string GraphPath, BatchPrefix;
  uint32_t NumBatches = 0;
  lvcu::LVCUOptions Opts;
  double LoadFactor = 0.7;
  bool Verify = false;
  bool CompareStatic = false;
  std::string ColorTriggerSpec = "none";
  bool RecolorCompaction = false;
  bool ProcessDel = true;
  std::string StorageTriggerSpec = "none";
  bool ShrinkBuckets = false;
  bool StorageStatsEveryBatch = false;
};

[[noreturn]] void Usage(const char *Prog) {
  std::fprintf(stderr,
               "usage: %s <graph> <batch-prefix> <numBatches>\n"
               "          [--color-trigger none|every:K|maxdeg[:R]|avgdeg[:R]] [--color-compaction sweep|recolor]\n"
               "          [--no-process-del]\n"
               "          [--storage-trigger none|dead-half|deg-half|all] [--shrink-buckets] [--storage-stats]\n"
               "          [--itr-max K] [--palette-base J] [--load-factor F] [--verify] [--compare-static]\n",
               Prog);
  std::exit(2);
}

Args ParseArgs(int Argc, char **Argv) {
  Args A;
  std::vector<std::string> Pos;
  for (int I = 1; I < Argc; ++I) {
    std::string S = Argv[I];
    auto Value = [&]() -> std::string {
      if (I + 1 >= Argc)
        Usage(Argv[0]);
      return Argv[++I];
    };
    if (S == "--itr-max")
      A.Opts.ItrMax = static_cast<uint32_t>(std::stoul(Value()));
    else if (S == "--palette-base")
      A.Opts.PaletteBase = static_cast<uint32_t>(std::stoul(Value()));
    else if (S == "--load-factor")
      A.LoadFactor = std::stod(Value());
    else if (S == "--verify")
      A.Verify = true;
    else if (S == "--compare-static")
      A.CompareStatic = true;
    else if (S == "--color-trigger")
      A.ColorTriggerSpec = Value();
    else if (S == "--color-compaction") {
      std::string M = Value();
      if (M != "sweep" && M != "recolor")
        Usage(Argv[0]);
      A.RecolorCompaction = (M == "recolor");
    } else if (S == "--no-process-del")
      A.ProcessDel = false;
    else if (S == "--storage-trigger")
      A.StorageTriggerSpec = Value();
    else if (S == "--shrink-buckets")
      A.ShrinkBuckets = true;
    else if (S == "--storage-stats")
      A.StorageStatsEveryBatch = true;
    else if (S.rfind("--", 0) == 0)
      Usage(Argv[0]);
    else
      Pos.push_back(S);
  }
  if (Pos.size() != 3)
    Usage(Argv[0]);
  A.GraphPath = Pos[0];
  A.BatchPrefix = Pos[1];
  A.NumBatches = static_cast<uint32_t>(std::stoul(Pos[2]));
  return A;
}

// Device copy of [U;V] -> [V;U] (both directions).
struct DeviceEdges {
  uint32_t *Src = nullptr, *Dst = nullptr;
  uint32_t Count = 0; // undirected edges; arrays hold 2*Count entries
  void Upload(const std::vector<uint32_t> &U, const std::vector<uint32_t> &V) {
    Free();
    Count = static_cast<uint32_t>(U.size());
    if (!Count)
      return;
    std::vector<uint32_t> S, D;
    lvcu::Symmetrize(U, V, S, D);
    LVCU_CHECK(cudaMalloc(&Src, sizeof(uint32_t) * S.size()));
    LVCU_CHECK(cudaMalloc(&Dst, sizeof(uint32_t) * D.size()));
    LVCU_CHECK(cudaMemcpy(Src, S.data(), sizeof(uint32_t) * S.size(), cudaMemcpyHostToDevice));
    LVCU_CHECK(cudaMemcpy(Dst, D.data(), sizeof(uint32_t) * D.size(), cudaMemcpyHostToDevice));
  }
  void Free() {
    cudaFree(Src);
    cudaFree(Dst);
    Src = Dst = nullptr;
    Count = 0;
  }
  ~DeviceEdges() { Free(); }
};

double GpuUsedMiB() {
  size_t Free = 0, Total = 0;
  LVCU_CHECK(cudaMemGetInfo(&Free, &Total));
  return static_cast<double>(Total - Free) / (1024.0 * 1024.0);
}

void PrintStorage(const char *Tag, const lvcc::StorageStats &S) {
  std::printf("# %s head_slabs=%llu chain_slabs=%llu pool_used=%llu live=%llu tombstones=%llu "
              "degree_mismatches=%llu\n",
              Tag, S.HeadSlabs, S.ChainSlabs, S.PoolUsed, S.Live, S.Tombstones, S.DegreeMismatches);
}

// Returns true if everything checks out.
bool VerifyState(lvcc::LVCUEngine<ViewT> &Algo, ViewT View, uint32_t N, const lvcc::RefGraph &Ref,
                 bool CheckNeighbors, const char *When) {
  std::vector<uint32_t> Colors = Algo.Colors();
  uint64_t HostBad = Ref.CountConflicts(Colors);
  unsigned long long GpuBad = Algo.Conflicts();

  uint32_t *D = nullptr;
  LVCU_CHECK(cudaMalloc(&D, sizeof(uint32_t) * std::max<uint32_t>(N, 1)));
  lvcu::DegreesKernel<<<lvcc::ThreadGrid(N), lvcc::kBlockSize>>>(View, N, D);
  std::vector<uint32_t> GpuDeg(N);
  LVCU_CHECK(cudaMemcpy(GpuDeg.data(), D, sizeof(uint32_t) * N, cudaMemcpyDeviceToHost));
  LVCU_CHECK(cudaFree(D));
  std::vector<uint32_t> RefDeg = Ref.Degrees();
  uint64_t DegMismatch = 0;
  for (size_t I = 0; I < RefDeg.size(); ++I)
    DegMismatch += (RefDeg[I] != GpuDeg[I]);

  uint64_t AdjMismatch = CheckNeighbors ? lvcc::CheckAdjacency(View, N, Ref) : 0;
  if (HostBad || GpuBad || DegMismatch || AdjMismatch) {
    std::fprintf(stderr,
                 "VERIFY FAILED (%s): host conflicts=%llu gpu conflicts=%llu degree mismatches=%llu "
                 "adjacency mismatches=%llu\n",
                 When, static_cast<unsigned long long>(HostBad), GpuBad, static_cast<unsigned long long>(DegMismatch),
                 static_cast<unsigned long long>(AdjMismatch));
    return false;
  }
  return true;
}

} // namespace

int main(int Argc, char **Argv) {
  Args A = ParseArgs(Argc, Argv);
  lvcc::ColorTrigger Trigger;
  lvcc::StorageTrigger StorageMode;
  try {
    Trigger = lvcc::ColorTrigger::Parse(A.ColorTriggerSpec);
    StorageMode = lvcc::ParseStorageTrigger(A.StorageTriggerSpec);
  } catch (const std::exception &E) {
    std::fprintf(stderr, "%s\n", E.what());
    return 2;
  }

  lvcu::EdgeList EL = lvcu::ReadGraphFile(A.GraphPath);
  const uint32_t N = EL.N;
  uint64_t NumEdges = EL.U.size();
  std::printf("# graph=%s n=%u m=%llu itr_max=%u palette_base=%u load_factor=%.2f alloc=<%d,%d>\n",
              A.GraphPath.c_str(), N, static_cast<unsigned long long>(NumEdges), A.Opts.ItrMax, A.Opts.PaletteBase,
              A.LoadFactor, LVCU_ALLOC_LOG_MEMBLOCKS, LVCU_ALLOC_SUPERBLOCKS);
  std::printf("# color_trigger=%s color_compaction=%s process_del=%d storage_trigger=%s shrink_buckets=%d\n",
              Trigger.Describe().c_str(), A.RecolorCompaction ? "recolor" : "sweep", A.ProcessDel ? 1 : 0,
              lvcc::StorageTriggerName(StorageMode), A.ShrinkBuckets ? 1 : 0);

  std::vector<uint32_t> DegreeHints(N, 0);
  for (size_t I = 0; I < EL.U.size(); ++I) {
    ++DegreeHints[EL.U[I]];
    ++DegreeHints[EL.V[I]];
  }

  std::unique_ptr<lvcc::RefGraph> Ref;
  if (A.Verify)
    Ref.reset(new lvcc::RefGraph(EL));
  const bool CheckNeighbors = A.Verify && StorageMode != lvcc::StorageTrigger::None;

  LVCU_CHECK(cudaSetDevice(0));
  LVCU_CHECK(cudaFree(nullptr));
  const double MemContext = GpuUsedMiB();
  std::unique_ptr<Allocator> Alloc{new Allocator};
  const double MemPool = GpuUsedMiB();
  GraphT Graph{N, *Alloc, A.LoadFactor, DegreeHints.data(), 0};

  lvcc::GpuTimer Timer;
  double MemBuildPeak = 0;
  {
    DeviceEdges Init;
    Init.Upload(EL.U, EL.V);
    Timer.Begin();
    if (Init.Count)
      Graph.InsertEdges(Init.Src, Init.Dst, 2 * Init.Count);
    float BuildMs = Timer.End();
    MemBuildPeak = GpuUsedMiB();
    std::printf("# build_ms=%.3f\n", BuildMs);
  }
  EL = lvcu::EdgeList{};
  const double MemGraph = GpuUsedMiB();

  ViewT View{Graph.GetDynamicGraphContext(), N};
  lvcc::LVCUEngine<ViewT> Algo(View, N, A.Opts);
  const double MemLvcu = GpuUsedMiB();
  lvcc::ColorCompactor<ViewT> Colors(View, N);
  lvcc::StorageCompactor<ViewT> Storage(View, N, StorageMode, A.ShrinkBuckets, A.LoadFactor);
  uint32_t *Scratch = nullptr;
  LVCU_CHECK(cudaMalloc(&Scratch, sizeof(uint32_t)));
  const double MemCompact = GpuUsedMiB();
  std::printf("# gpu_mem_mib context=%.0f slab_pool=%.0f graph=%.0f lvcu_state=%.0f compaction_state=%.0f "
              "total=%.0f build_peak=%.0f\n",
              MemContext, MemPool - MemContext, MemGraph - MemPool, MemLvcu - MemGraph, MemCompact - MemLvcu,
              MemCompact, MemBuildPeak);

  auto St = Algo.Static();
  lvcc::ColorSummary S0 = Colors.Summarize(Algo.DeviceColors());
  uint32_t MaxDeg = lvcc::MaxDegree(View, N, Scratch);
  std::printf("# static_ms=%.3f static_rounds=%u static_colors=%u static_distinct=%u max_deg=%u\n", St.Ms, St.Rounds,
              S0.MaxPlusOne, S0.Distinct, MaxDeg);
  Trigger.Init(MaxDeg, NumEdges);
  PrintStorage("storage_initial", Storage.Scan());

  bool AllOk = true;
  if (A.Verify)
    AllOk &= VerifyState(Algo, View, N, *Ref, CheckNeighbors, "initial coloring");

  std::printf("batch,n_del,n_ins,t_graph_del,t_proc_del,t_graph_ins,t_proc_ins,t_resolve,t_storage,t_trigger,"
              "t_color,t_total,rounds,recolors,num_edges,max_deg,num_colors,distinct,color_compacted,compact_changed,"
              "storage_vertices,shrunk,slabs_freed,head_slabs,chain_slabs,pool_used,tombstones,conflicts\n");
  uint32_t NumColorCompactions = 0;
  uint64_t TotalStorageVertices = 0, TotalShrunk = 0, TotalSlabsFreed = 0;
  for (uint32_t B = 0; B < A.NumBatches; ++B) {
    std::string Path = A.BatchPrefix + ".batch." + std::to_string(B);
    lvcu::Batch Bt = lvcu::ReadBatchFile(Path, N);
    DeviceEdges Del, Ins;
    Del.Upload(Bt.DelU, Bt.DelV);
    Ins.Upload(Bt.InsU, Bt.InsV);

    Algo.BeginBatch();
    float TStorage = 0.0f;

    Timer.Begin();
    if (Del.Count)
      Graph.DeleteEdges(Del.Src, Del.Dst, 2 * Del.Count);
    float TGraphDel = Timer.End();
    TStorage += Storage.OnDeletions(Del.Src, 2 * Del.Count);
    float TProcDel = A.ProcessDel ? Algo.ProcessDeletions(Del.Src, Del.Dst, Del.Count) : 0.0f;

    Timer.Begin();
    if (Ins.Count)
      Graph.InsertEdges(Ins.Src, Ins.Dst, 2 * Ins.Count);
    float TGraphIns = Timer.End();
    TStorage += Storage.OnInsertions(Ins.Src, 2 * Ins.Count);
    float TProcIns = Algo.ProcessInsertions(Ins.Src, Ins.Dst, Ins.Count);

    auto R = Algo.Resolve();
    unsigned long long Recolors = Algo.RecolorsThisBatch();
    NumEdges = NumEdges - Del.Count + Ins.Count;

    // Storage first: it shortens the neighbor scans the color sweep does.
    lvcc::StorageCompactionResult SR = Storage.Compact(Graph, Del.Src, 2 * Del.Count);
    TStorage += SR.Ms;
    TotalStorageVertices += SR.Vertices;
    TotalShrunk += SR.Shrunk;
    TotalSlabsFreed += SR.SlabsFreed;

    float TTrigger = 0.0f;
    if (Trigger.NeedsMaxDegree()) {
      Timer.Begin();
      MaxDeg = lvcc::MaxDegree(View, N, Scratch);
      TTrigger = Timer.End();
    } else {
      MaxDeg = lvcc::MaxDegree(View, N, Scratch); // reported only, not timed
    }
    bool Fire = Trigger.Check(MaxDeg, NumEdges);
    lvcc::ColorCompactionResult CR;
    if (Fire) {
      Colors.Snapshot(Algo.DeviceColors());
      if (A.RecolorCompaction) {
        CR.Before = Colors.Summarize(Algo.DeviceColors());
        CR.Ms = Algo.Static().Ms;
        CR.After = Colors.Summarize(Algo.DeviceColors());
      } else {
        CR = Colors.Run(Algo.DeviceColors());
      }
      CR.Changed = Colors.CountChanged(Algo.DeviceColors());
      Algo.ResetPrev();
      ++NumColorCompactions;
    }
    float Total = TGraphDel + TProcDel + TGraphIns + TProcIns + R.Ms + TStorage + TTrigger + CR.Ms;
    lvcc::ColorSummary CS = Colors.Summarize(Algo.DeviceColors());

    long long Conflicts = -1;
    if (A.Verify) {
      Ref->Apply(Bt);
      Conflicts = static_cast<long long>(Ref->CountConflicts(Algo.Colors()));
      AllOk &= VerifyState(Algo, View, N, *Ref, CheckNeighbors, Path.c_str());
      if (SR.DegreeMismatches) {
        std::fprintf(stderr, "VERIFY FAILED (%s): %llu compacted vertices have live keys != degree\n", Path.c_str(),
                     SR.DegreeMismatches);
        AllOk = false;
      }
      if (Fire && !A.RecolorCompaction &&
          (CR.After.Distinct > CR.Before.Distinct || CR.After.MaxPlusOne != CR.After.Distinct)) {
        std::fprintf(stderr, "VERIFY FAILED (%s): color compaction %u/%u -> %u/%u (max+1/distinct)\n", Path.c_str(),
                     CR.Before.MaxPlusOne, CR.Before.Distinct, CR.After.MaxPlusOne, CR.After.Distinct);
        AllOk = false;
      }
    }
    long long HeadSlabs = -1, ChainSlabs = -1, PoolUsed = -1, Tombstones = -1;
    if (A.StorageStatsEveryBatch) {
      lvcc::StorageStats SS = Storage.Scan();
      HeadSlabs = static_cast<long long>(SS.HeadSlabs);
      ChainSlabs = static_cast<long long>(SS.ChainSlabs);
      PoolUsed = static_cast<long long>(SS.PoolUsed);
      Tombstones = static_cast<long long>(SS.Tombstones);
      if (A.Verify && SS.DegreeMismatches) {
        std::fprintf(stderr, "VERIFY FAILED (%s): %llu vertices have live keys != degree\n", Path.c_str(),
                     SS.DegreeMismatches);
        AllOk = false;
      }
    }
    std::printf("%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%llu,%llu,%u,%u,%u,%d,%llu,%u,%u,%llu,%lld,"
                "%lld,%lld,%lld,%lld\n",
                B, Del.Count, Ins.Count, TGraphDel, TProcDel, TGraphIns, TProcIns, R.Ms, TStorage, TTrigger, CR.Ms,
                Total, R.Rounds, Recolors, static_cast<unsigned long long>(NumEdges), MaxDeg, CS.MaxPlusOne,
                CS.Distinct, Fire ? 1 : 0, CR.Changed, SR.Vertices, SR.Shrunk, SR.SlabsFreed, HeadSlabs, ChainSlabs,
                PoolUsed, Tombstones, Conflicts);
    std::fflush(stdout);
  }

  lvcc::ColorSummary CF = Colors.Summarize(Algo.DeviceColors());
  std::printf("# final_coloring: max_plus_one=%u distinct=%u color_compactions=%u\n", CF.MaxPlusOne, CF.Distinct,
              NumColorCompactions);
  std::printf("# storage_compaction: vertices=%llu shrunk=%llu slabs_freed=%llu\n",
              static_cast<unsigned long long>(TotalStorageVertices), static_cast<unsigned long long>(TotalShrunk),
              static_cast<unsigned long long>(TotalSlabsFreed));
  lvcc::StorageStats SF = Storage.Scan();
  PrintStorage("storage_final", SF);
  if (A.Verify && SF.DegreeMismatches)
    AllOk = false;

  if (A.CompareStatic) {
    auto Fresh = Algo.Static();
    lvcc::ColorSummary CFresh = Colors.Summarize(Algo.DeviceColors());
    std::printf("# from_scratch_on_final_graph: static_ms=%.3f rounds=%u colors=%u distinct=%u\n", Fresh.Ms,
                Fresh.Rounds, CFresh.MaxPlusOne, CFresh.Distinct);
    if (A.Verify)
      AllOk &= VerifyState(Algo, View, N, *Ref, false, "final from-scratch coloring");
  }

  cudaFree(Scratch);
  if (A.Verify)
    std::printf("# verify=%s\n", AllOk ? "PASS" : "FAIL");
  return AllOk ? 0 : 1;
}
