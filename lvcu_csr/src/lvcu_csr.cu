// LVCU on a dynamic CSR (the storage used by the LVCU paper), driven exactly like the
// Meerkat driver of Part 1 (../lvcu/src/lvcu_meerkat.cu): same algorithm class and
// kernels (../lvcu/include, unmodified), same batch files, same per-batch sequence,
// same CSV columns. Only the graph storage differs.
//
// usage: lvcu_csr <graph> <batch-prefix> <numBatches> [options]
//   --itr-max K        rounds that also run UpdateNeighbors (default 0 = simple LVCU)
//   --palette-base J   first color of the SC' window (paper's j; default 0 = first-fit)
//   --csr-update M     merge (default; linear per-batch merge) | rebuild (full radix sort)
//   --um               allocate Off/Adj with cudaMallocManaged (the paper's unified memory)
//   --prefetch         with --um: prefetch Off/Adj to the GPU after every rebuild
//   --verify           after every batch: coloring vs an independent host edge set, GPU
//                      conflict count, degrees, and every vertex's neighbor set
//   --compare-static   at the end, recolor the final graph from scratch for reference
//
// Output: '#' comment lines, then CSV with one row per batch (times in ms).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "lvcc/GraphChecks.cuh" // CheckAdjacency (from ../lvcu_compact, read-only)
#include "lvcc/RefGraph.h"
#include "lvcu/HostUtils.h"
#include "lvcu/LVCU.cuh"
#include "lvcu_csr/CsrGraph.cuh"

using ViewT = lvcu_csr::CsrView;

namespace {

struct Args {
  std::string GraphPath, BatchPrefix;
  uint32_t NumBatches = 0;
  lvcu::LVCUOptions Opts;
  lvcu_csr::CsrOptions Csr;
  bool Verify = false;
  bool CompareStatic = false;
};

[[noreturn]] void Usage(const char *Prog) {
  std::fprintf(stderr,
               "usage: %s <graph> <batch-prefix> <numBatches> [--itr-max K] [--palette-base J]\n"
               "          [--csr-update merge|rebuild] [--um] [--prefetch] [--verify] [--compare-static]\n",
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
    else if (S == "--csr-update") {
      std::string M = Value();
      if (M == "merge")
        A.Csr.Mode = lvcu_csr::UpdateMode::Merge;
      else if (M == "rebuild")
        A.Csr.Mode = lvcu_csr::UpdateMode::Rebuild;
      else
        Usage(Argv[0]);
    } else if (S == "--um")
      A.Csr.Mem = lvcu_csr::MemKind::Managed;
    else if (S == "--prefetch")
      A.Csr.Prefetch = true;
    else if (S == "--verify")
      A.Verify = true;
    else if (S == "--compare-static")
      A.CompareStatic = true;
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

// Device copy of [U;V] -> [V;U] (both directions), as in the Part 1 driver.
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

size_t DistinctColors(std::vector<uint32_t> Colors) {
  std::sort(Colors.begin(), Colors.end());
  return static_cast<size_t>(std::unique(Colors.begin(), Colors.end()) - Colors.begin());
}

// Returns true if everything checks out.
bool VerifyState(lvcu::LVCU<ViewT> &Algo, ViewT View, uint32_t N, const lvcc::RefGraph &Ref, const char *When) {
  std::vector<uint32_t> Colors = Algo.Colors();
  uint64_t HostBad = Ref.CountConflicts(Colors);
  unsigned long long GpuBad = Algo.Conflicts();
  std::vector<uint32_t> RefDeg = Ref.Degrees(), GpuDeg = Algo.Degrees();
  uint64_t DegMismatch = 0;
  for (size_t I = 0; I < RefDeg.size(); ++I)
    DegMismatch += (RefDeg[I] != GpuDeg[I]);
  uint64_t AdjMismatch = lvcc::CheckAdjacency(View, N, Ref);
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

  lvcu::EdgeList EL = lvcu::ReadGraphFile(A.GraphPath);
  const uint32_t N = EL.N;
  std::printf("# graph=%s n=%u m=%zu itr_max=%u palette_base=%u storage=csr csr_update=%s memory=%s%s\n",
              A.GraphPath.c_str(), N, EL.U.size(), A.Opts.ItrMax, A.Opts.PaletteBase,
              A.Csr.Mode == lvcu_csr::UpdateMode::Merge ? "merge" : "rebuild",
              A.Csr.Mem == lvcu_csr::MemKind::Managed ? "managed" : "device",
              A.Csr.Mem == lvcu_csr::MemKind::Managed && A.Csr.Prefetch ? "+prefetch" : "");

  std::unique_ptr<lvcc::RefGraph> Ref;
  if (A.Verify)
    Ref.reset(new lvcc::RefGraph(EL));

  LVCU_CHECK(cudaSetDevice(0));
  LVCU_CHECK(cudaFree(nullptr)); // create the context so the baseline includes it
  const double MemContext = GpuUsedMiB();
  lvcu_csr::CsrGraph Graph{N, A.Csr};

  lvcu::GpuTimer Timer;
  double MemBuildPeak = 0;
  {
    DeviceEdges Init;
    Init.Upload(EL.U, EL.V);
    Timer.Begin();
    Graph.Build(Init.Src, Init.Dst, 2 * Init.Count);
    float BuildMs = Timer.End();
    MemBuildPeak = GpuUsedMiB(); // includes the temporary initial edge arrays
    std::printf("# build_ms=%.3f\n", BuildMs);
  }
  EL = lvcu::EdgeList{}; // release host copy
  const double MemGraph = GpuUsedMiB();

  ViewT View = Graph.View();
  lvcu::LVCU<ViewT> Algo(View, N, A.Opts);
  const double MemLvcu = GpuUsedMiB();
  std::printf("# gpu_mem_mib context=%.0f graph=%.0f lvcu_state=%.0f total=%.0f build_peak=%.0f "
              "graph_live=%.0f graph_alloc=%.0f\n",
              MemContext, MemGraph - MemContext, MemLvcu - MemGraph, MemLvcu, MemBuildPeak,
              Graph.LiveBytes() / 1048576.0, Graph.AllocatedBytes() / 1048576.0);

  auto St = Algo.Static();
  std::printf("# static_ms=%.3f static_rounds=%u static_colors=%u\n", St.Ms, St.Rounds, Algo.NumColors());
  bool AllOk = true;
  if (A.Verify)
    AllOk &= VerifyState(Algo, View, N, *Ref, "initial coloring");

  double MemUpdatePeak = GpuUsedMiB();
  std::printf("batch,n_del,n_ins,t_graph_del,t_proc_del,t_graph_ins,t_proc_ins,t_resolve,t_total,"
              "rounds,recolors,num_colors,conflicts\n");
  for (uint32_t B = 0; B < A.NumBatches; ++B) {
    std::string Path = A.BatchPrefix + ".batch." + std::to_string(B);
    lvcu::Batch Bt = lvcu::ReadBatchFile(Path, N);
    DeviceEdges Del, Ins;
    Del.Upload(Bt.DelU, Bt.DelV);
    Ins.Upload(Bt.InsU, Bt.InsV);

    Algo.BeginBatch();

    Timer.Begin();
    if (Del.Count)
      Graph.ApplyDeletions(Del.Src, Del.Dst, 2 * Del.Count);
    float TGraphDel = Timer.End();
    float TProcDel = Algo.ProcessDeletions(Del.Src, Del.Dst, Del.Count);

    Timer.Begin();
    Graph.ApplyInsertions(Ins.Src, Ins.Dst, 2 * Ins.Count); // also compacts away the deletions
    float TGraphIns = Timer.End();
    MemUpdatePeak = std::max(MemUpdatePeak, GpuUsedMiB());
    float TProcIns = Algo.ProcessInsertions(Ins.Src, Ins.Dst, Ins.Count);

    auto R = Algo.Resolve();
    float Total = TGraphDel + TProcDel + TGraphIns + TProcIns + R.Ms;

    long long Conflicts = -1;
    if (A.Verify) {
      Ref->Apply(Bt);
      Conflicts = static_cast<long long>(Ref->CountConflicts(Algo.Colors()));
      AllOk &= VerifyState(Algo, View, N, *Ref, Path.c_str());
    }
    std::printf("%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%llu,%u,%lld\n", B, Del.Count, Ins.Count, TGraphDel,
                TProcDel, TGraphIns, TProcIns, R.Ms, Total, R.Rounds, Algo.RecolorsThisBatch(), Algo.NumColors(),
                Conflicts);
    std::fflush(stdout);
  }

  std::printf("# final_coloring: max_plus_one=%u distinct=%zu\n", Algo.NumColors(), DistinctColors(Algo.Colors()));
  std::printf("# gpu_mem_final_mib total=%.0f update_peak=%.0f graph_live=%.0f graph_alloc=%.0f entries=%llu "
              "missing_deletes=%llu\n",
              GpuUsedMiB(), MemUpdatePeak, Graph.LiveBytes() / 1048576.0, Graph.AllocatedBytes() / 1048576.0,
              static_cast<unsigned long long>(Graph.NumEntries()), Graph.MissingDeletes());

  if (A.CompareStatic) {
    auto Fresh = Algo.Static();
    std::printf("# from_scratch_on_final_graph: static_ms=%.3f rounds=%u colors=%u distinct=%zu\n", Fresh.Ms,
                Fresh.Rounds, Algo.NumColors(), DistinctColors(Algo.Colors()));
    if (A.Verify)
      AllOk &= VerifyState(Algo, View, N, *Ref, "final from-scratch coloring");
  }

  if (A.Verify)
    std::printf("# verify=%s\n", AllOk ? "PASS" : "FAIL");
  return AllOk ? 0 : 1;
}
