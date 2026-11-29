// Experiment driver for explore_experiment/ (E2-E5). Compiled once per graph storage
// (xe_csr, xe_hornet, xe_custinger, xe_meerkat; see include/xe/Backends.cuh). The LVCU
// algorithm is the unmodified Part 1 code (../lvcu/include); the per-batch sequence and
// the timer placement are the same as in the lvcu_* drivers.
//
// usage: xe_<storage> <graph> <batch-prefix> <numBatches> [options]
//   --mode lvcu|recompute  lvcu (default): update the graph and run LVCU.
//                          recompute: update the graph, then color it from scratch
//                          (lvcu::LVCU::Static, the same speculative greedy used for the
//                          initial coloring): the "static baseline" of the paper, here
//                          with the graph update included.
//   --scan-every K         after every K-th batch run the neighbor-scan benchmark (E3)
//   --kernels warp|thread  thread: the paper's one-thread-per-vertex mapping (CSR only, E5)
//   --csr-update merge|rebuild, --um, --prefetch   CSR storage options (see ../lvcu_csr)
//   --dedup                Hornet: removeGraphDuplicates on insert
//   --itr-max K, --palette-base J, --verify, --compare-static   as in Part 1
//
// CSV columns (times in ms): batch,n_del,n_ins,t_graph_del,t_proc_del,t_graph_ins,
//   t_proc_ins,t_resolve,t_static,t_total,rounds,recolors,num_colors,conflicts,
//   scan_ms,scan_entries,gpu_mib
//   t_total = graph update + (LVCU steps | from-scratch coloring).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "xe/Backends.cuh"

#include "lvcc/GraphChecks.cuh"
#include "lvcc/RefGraph.h"
#include "xe/ScanBench.cuh"
#if defined(XE_BACKEND_CSR)
#include "xe/ThreadLVCU.cuh"
#endif

namespace {

using xe::Args;
using View = xe::Backend::View;

[[noreturn]] void Usage(const char *Prog) {
  std::fprintf(stderr,
               "usage: %s <graph> <batch-prefix> <numBatches> [--mode lvcu|recompute] [--scan-every K]\n"
               "          [--kernels warp|thread] [--csr-update merge|rebuild] [--um] [--prefetch] [--dedup]\n"
               "          [--itr-max K] [--palette-base J] [--verify] [--compare-static]\n",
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
    if (S == "--mode") {
      std::string M = Value();
      if (M == "lvcu")
        A.RunMode = xe::Mode::Lvcu;
      else if (M == "recompute")
        A.RunMode = xe::Mode::Recompute;
      else
        Usage(Argv[0]);
    } else if (S == "--kernels") {
      std::string M = Value();
      if (M == "warp")
        A.Map = xe::Kernels::Warp;
      else if (M == "thread")
        A.Map = xe::Kernels::Thread;
      else
        Usage(Argv[0]);
    } else if (S == "--scan-every")
      A.ScanEvery = static_cast<uint32_t>(std::stoul(Value()));
    else if (S == "--csr-update") {
      A.CsrUpdate = Value();
      if (A.CsrUpdate != "merge" && A.CsrUpdate != "rebuild")
        Usage(Argv[0]);
    } else if (S == "--um")
      A.Um = true;
    else if (S == "--prefetch")
      A.Prefetch = true;
    else if (S == "--dedup")
      A.Dedup = true;
    else if (S == "--itr-max")
      A.Opts.ItrMax = static_cast<uint32_t>(std::stoul(Value()));
    else if (S == "--palette-base")
      A.Opts.PaletteBase = static_cast<uint32_t>(std::stoul(Value()));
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

size_t DistinctColors(std::vector<uint32_t> Colors) {
  std::sort(Colors.begin(), Colors.end());
  return static_cast<size_t>(std::unique(Colors.begin(), Colors.end()) - Colors.begin());
}

template <typename AlgoT>
bool VerifyState(AlgoT &Algo, View G, uint32_t N, const lvcc::RefGraph &Ref, const char *When) {
  std::vector<uint32_t> Colors = Algo.Colors();
  uint64_t HostBad = Ref.CountConflicts(Colors);
  unsigned long long GpuBad = Algo.Conflicts();
  std::vector<uint32_t> RefDeg = Ref.Degrees(), GpuDeg = Algo.Degrees();
  uint64_t DegMismatch = 0;
  for (size_t I = 0; I < RefDeg.size(); ++I)
    DegMismatch += (RefDeg[I] != GpuDeg[I]);
  uint64_t AdjMismatch = lvcc::CheckAdjacency(G, N, Ref);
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

template <typename AlgoT>
int Run(const Args &A, xe::Backend &Graph, AlgoT &Algo, View G, uint32_t N, lvcc::RefGraph *Ref) {
  lvcu::GpuTimer Timer;
  xe::ScanBench Scan(N);
  auto St = Algo.Static();
  std::printf("# static_ms=%.3f static_rounds=%u static_colors=%u\n", St.Ms, St.Rounds, Algo.NumColors());
  bool AllOk = true;
  if (Ref)
    AllOk &= VerifyState(Algo, G, N, *Ref, "initial coloring");
  if (A.ScanEvery) {
    unsigned long long Entries = 0;
    float Ms = Scan.Run(G, Entries);
    std::printf("# scan_initial ms=%.3f entries=%llu\n", Ms, Entries);
  }

  std::printf("batch,n_del,n_ins,t_graph_del,t_proc_del,t_graph_ins,t_proc_ins,t_resolve,t_static,t_total,"
              "rounds,recolors,num_colors,conflicts,scan_ms,scan_entries,gpu_mib\n");
  for (uint32_t B = 0; B < A.NumBatches; ++B) {
    std::string Path = A.BatchPrefix + ".batch." + std::to_string(B);
    lvcu::Batch Bt = lvcu::ReadBatchFile(Path, N);
    xe::DeviceEdges Del, Ins;
    Del.Upload(Bt.DelU, Bt.DelV);
    Ins.Upload(Bt.InsU, Bt.InsV);

    Graph.Prepare(Del); // untimed (cuSTINGER builds its batch object here)
    Algo.BeginBatch();
    Timer.Begin();
    Graph.ApplyDeletions(Del);
    float TGraphDel = Timer.End();
    float TProcDel = 0, TProcIns = 0, TResolve = 0, TStatic = 0;
    uint32_t Rounds = 0;
    if (A.RunMode == xe::Mode::Lvcu)
      TProcDel = Algo.ProcessDeletions(Del.Src, Del.Dst, Del.Count);

    Graph.Prepare(Ins); // untimed
    Timer.Begin();
    Graph.ApplyInsertions(Ins);
    float TGraphIns = Timer.End();
    if (A.RunMode == xe::Mode::Lvcu) {
      TProcIns = Algo.ProcessInsertions(Ins.Src, Ins.Dst, Ins.Count);
      auto R = Algo.Resolve();
      TResolve = R.Ms;
      Rounds = R.Rounds;
    } else {
      auto R = Algo.Static();
      TStatic = R.Ms;
      Rounds = R.Rounds;
    }
    float Total = TGraphDel + TProcDel + TGraphIns + TProcIns + TResolve + TStatic;
    const double Mib = xe::GpuUsedMiB();

    float ScanMs = -1;
    unsigned long long Entries = 0;
    if (A.ScanEvery && (B + 1) % A.ScanEvery == 0)
      ScanMs = Scan.Run(G, Entries);

    long long Conflicts = -1;
    if (Ref) {
      Ref->Apply(Bt);
      Conflicts = static_cast<long long>(Ref->CountConflicts(Algo.Colors()));
      AllOk &= VerifyState(Algo, G, N, *Ref, Path.c_str());
    }
    std::printf("%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%llu,%u,%lld,%.3f,%llu,%.0f\n", B, Del.Count,
                Ins.Count, TGraphDel, TProcDel, TGraphIns, TProcIns, TResolve, TStatic, Total, Rounds,
                Algo.RecolorsThisBatch(), Algo.NumColors(), Conflicts, ScanMs, Entries, Mib);
    std::fflush(stdout);
  }
  std::printf("# final_coloring: max_plus_one=%u distinct=%zu\n", Algo.NumColors(), DistinctColors(Algo.Colors()));
  std::printf("# storage_final %s gpu_mib=%.0f\n", Graph.Info().c_str(), xe::GpuUsedMiB());
  if (A.CompareStatic) {
    auto Fresh = Algo.Static();
    std::printf("# from_scratch_on_final_graph: static_ms=%.3f rounds=%u colors=%u distinct=%zu\n", Fresh.Ms,
                Fresh.Rounds, Algo.NumColors(), DistinctColors(Algo.Colors()));
    if (Ref)
      AllOk &= VerifyState(Algo, G, N, *Ref, "final from-scratch coloring");
  }
  if (Ref)
    std::printf("# verify=%s\n", AllOk ? "PASS" : "FAIL");
  return AllOk ? 0 : 1;
}

} // namespace

int main(int Argc, char **Argv) {
  Args A = ParseArgs(Argc, Argv);
  lvcu::EdgeList EL = lvcu::ReadGraphFile(A.GraphPath);
  const uint32_t N = EL.N;
  std::printf("# graph=%s n=%u m=%zu storage=%s mode=%s kernels=%s itr_max=%u palette_base=%u scan_every=%u\n",
              A.GraphPath.c_str(), N, EL.U.size(), xe::Backend::Name(),
              A.RunMode == xe::Mode::Lvcu ? "lvcu" : "recompute", A.Map == xe::Kernels::Warp ? "warp" : "thread",
              A.Opts.ItrMax, A.Opts.PaletteBase, A.ScanEvery);

  std::unique_ptr<lvcc::RefGraph> Ref;
  if (A.Verify)
    Ref.reset(new lvcc::RefGraph(EL));

  LVCU_CHECK(cudaSetDevice(0));
  LVCU_CHECK(cudaFree(nullptr));
  const double MemContext = xe::GpuUsedMiB();
  xe::Backend Graph(A, EL);
  const double MemGraph = xe::GpuUsedMiB();
  std::printf("# build_ms=%.3f gpu_mem_mib context=%.0f graph=%.0f %s\n", Graph.BuildMs(), MemContext,
              MemGraph - MemContext, Graph.Info().c_str());
  EL = lvcu::EdgeList{};
  View G = Graph.GetView();

  if (A.Map == xe::Kernels::Thread) {
#if defined(XE_BACKEND_CSR)
    xe::ThreadLVCU Algo(G, N, A.Opts);
    return Run(A, Graph, Algo, G, N, Ref.get());
#else
    std::fprintf(stderr, "--kernels thread is implemented for CSR only (xe_csr)\n");
    return 2;
#endif
  }
  lvcu::LVCU<View> Algo(G, N, A.Opts);
  return Run(A, Graph, Algo, G, N, Ref.get());
}
