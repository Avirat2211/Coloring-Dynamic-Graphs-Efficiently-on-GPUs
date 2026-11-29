// One adapter per graph storage, with the same interface, so the experiment driver is
// written once. Exactly one backend is compiled into each executable (their headers do
// not mix: Hornet brings its own CUB-era utilities, Meerkat needs MeerkatCompat first):
//   -DXE_BACKEND_CSR | -DXE_BACKEND_HORNET | -DXE_BACKEND_CUSTINGER | -DXE_BACKEND_MEERKAT
// The storages themselves come read-only from ../lvcu_csr, ../lvcu_hornet,
// ../lvcu_custinger and ../lvcu (Meerkat), exactly as their own drivers use them.
//
// Interface:
//   Backend(const Args&, const lvcu::EdgeList&)  builds the graph; BuildMs() tells how long
//   Prepare(DeviceEdges&)                        untimed per-phase setup (cuSTINGER batch)
//   ApplyDeletions(DeviceEdges&) / ApplyInsertions(DeviceEdges&)   timed by the driver
//   GetView()                                    warp view for the LVCU kernels
//   Info()                                       extra '#' line at the end
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "xe/Common.h"

#if defined(XE_BACKEND_MEERKAT)
#include "lvcu/MeerkatCompat.cuh" // must precede Meerkat headers
#include "Graph/SlabGraph.cuh"
#include "lvcu/MeerkatView.cuh"
#elif defined(XE_BACKEND_CSR)
#include "lvcu_csr/CsrGraph.cuh"
#elif defined(XE_BACKEND_HORNET)
#include "lvcu_hornet/HornetGraph.cuh"
#elif defined(XE_BACKEND_CUSTINGER)
#include "lvcu_custinger/CuStingerGraph.cuh"
#else
#error "define one of XE_BACKEND_CSR, XE_BACKEND_HORNET, XE_BACKEND_CUSTINGER, XE_BACKEND_MEERKAT"
#endif

namespace xe {

#if defined(XE_BACKEND_MEERKAT)

#ifndef LVCU_ALLOC_LOG_MEMBLOCKS
#define LVCU_ALLOC_LOG_MEMBLOCKS 9
#endif
#ifndef LVCU_ALLOC_SUPERBLOCKS
#define LVCU_ALLOC_SUPERBLOCKS 48
#endif

class Backend {
public:
  using AllocPolicy = FullAllocatorPolicy<LVCU_ALLOC_LOG_MEMBLOCKS, LVCU_ALLOC_SUPERBLOCKS, 1>;
  using Allocator = typename AllocPolicy::DynamicAllocatorT;
  using GraphT = DynGraph<UnweightedEdgePolicyT<AllocPolicy>>;
  using View = lvcu::MeerkatView<typename GraphT::GraphContextT>;
  static const char *Name() { return "meerkat"; }

  Backend(const Args &, const lvcu::EdgeList &EL) {
    std::vector<uint32_t> Hints(EL.N, 0);
    for (size_t I = 0; I < EL.U.size(); ++I) {
      ++Hints[EL.U[I]];
      ++Hints[EL.V[I]];
    }
    Alloc.reset(new Allocator);
    G.reset(new GraphT{EL.N, *Alloc, 0.7, Hints.data(), 0});
    DeviceEdges Init;
    Init.Upload(EL.U, EL.V);
    lvcu::GpuTimer T;
    T.Begin();
    if (Init.Count)
      G->InsertEdges(Init.Src, Init.Dst, 2 * Init.Count);
    Build = T.End();
    N = EL.N;
  }
  void Prepare(DeviceEdges &) {}
  void ApplyDeletions(DeviceEdges &E) {
    if (E.Count)
      G->DeleteEdges(E.Src, E.Dst, 2 * E.Count);
  }
  void ApplyInsertions(DeviceEdges &E) {
    if (E.Count)
      G->InsertEdges(E.Src, E.Dst, 2 * E.Count);
  }
  View GetView() { return View{G->GetDynamicGraphContext(), N}; }
  float BuildMs() const { return Build; }
  std::string Info() { return "alloc=<" + std::to_string(LVCU_ALLOC_LOG_MEMBLOCKS) + "," +
                              std::to_string(LVCU_ALLOC_SUPERBLOCKS) + ">"; }

private:
  std::unique_ptr<Allocator> Alloc; // must outlive the graph
  std::unique_ptr<GraphT> G;
  uint32_t N = 0;
  float Build = 0;
};

#elif defined(XE_BACKEND_CSR)

class Backend {
public:
  using View = lvcu_csr::CsrView;
  static const char *Name() { return "csr"; }

  Backend(const Args &A, const lvcu::EdgeList &EL) {
    lvcu_csr::CsrOptions O;
    O.Mode = (A.CsrUpdate == "rebuild") ? lvcu_csr::UpdateMode::Rebuild : lvcu_csr::UpdateMode::Merge;
    O.Mem = A.Um ? lvcu_csr::MemKind::Managed : lvcu_csr::MemKind::Device;
    O.Prefetch = A.Prefetch;
    G.reset(new lvcu_csr::CsrGraph(EL.N, O));
    DeviceEdges Init;
    Init.Upload(EL.U, EL.V);
    lvcu::GpuTimer T;
    T.Begin();
    G->Build(Init.Src, Init.Dst, 2 * Init.Count);
    Build = T.End();
    Desc = A.CsrUpdate + (A.Um ? (A.Prefetch ? ",managed+prefetch" : ",managed") : ",device");
  }
  void Prepare(DeviceEdges &) {}
  void ApplyDeletions(DeviceEdges &E) {
    if (E.Count)
      G->ApplyDeletions(E.Src, E.Dst, 2 * E.Count);
  }
  void ApplyInsertions(DeviceEdges &E) { G->ApplyInsertions(E.Src, E.Dst, 2 * E.Count); }
  View GetView() { return G->View(); }
  float BuildMs() const { return Build; }
  std::string Info() {
    return "csr=" + Desc + " graph_live_mib=" + std::to_string(G->LiveBytes() / 1048576.0) +
           " graph_alloc_mib=" + std::to_string(G->AllocatedBytes() / 1048576.0);
  }

private:
  std::unique_ptr<lvcu_csr::CsrGraph> G;
  float Build = 0;
  std::string Desc;
};

#elif defined(XE_BACKEND_HORNET)

class Backend {
public:
  using View = lvcu_hornet::HornetView;
  static const char *Name() { return "hornet"; }

  Backend(const Args &A, const lvcu::EdgeList &EL) {
    std::vector<lvcu_hornet::vid_t> Off, Adj;
    HostCsr(EL, Off, Adj);
    lvcu::GpuTimer T;
    T.Begin();
    G.reset(new lvcu_hornet::HornetGraph(EL.N, Off, Adj, A.Dedup));
    Build = T.End();
  }
  void Prepare(DeviceEdges &) {}
  void ApplyDeletions(DeviceEdges &E) { G->ApplyDeletions(E.Src, E.Dst, 2 * E.Count); }
  void ApplyInsertions(DeviceEdges &E) { G->ApplyInsertions(E.Src, E.Dst, 2 * E.Count); }
  View GetView() { return G->View(); }
  float BuildMs() const { return Build; }
  std::string Info() { return "entries=" + std::to_string(G->NumEntries()); }

private:
  std::unique_ptr<lvcu_hornet::HornetGraph> G;
  float Build = 0;
};

#elif defined(XE_BACKEND_CUSTINGER)

class Backend {
public:
  using View = lvcu_custinger::CuStingerView;
  static const char *Name() { return "custinger"; }

  Backend(const Args &, const lvcu::EdgeList &EL) {
    std::vector<length_t> Off;
    std::vector<vertexId_t> Adj;
    HostCsr(EL, Off, Adj);
    lvcu::GpuTimer T;
    T.Begin();
    G.reset(new lvcu_custinger::CuStingerGraph(EL.N, Off, Adj));
    Build = T.End();
  }
  void Prepare(DeviceEdges &E) { G->Prepare(E.HSrc, E.HDst); } // untimed
  void ApplyDeletions(DeviceEdges &) { G->ApplyDeletions(); }
  void ApplyInsertions(DeviceEdges &) { G->ApplyInsertions(); }
  View GetView() { return G->View(); }
  float BuildMs() const { return Build; }
  std::string Info() {
    return "entries=" + std::to_string(G->EdgesUsed()) + " allocated_entries=" + std::to_string(G->EdgesAllocated()) +
           " reallocated_vertices=" + std::to_string(G->ReallocatedVertices());
  }

private:
  std::unique_ptr<lvcu_custinger::CuStingerGraph> G;
  float Build = 0;
};

#endif

} // namespace xe
