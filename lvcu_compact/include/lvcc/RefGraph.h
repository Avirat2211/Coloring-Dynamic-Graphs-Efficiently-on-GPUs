// Independent host copy of the undirected edge set, used to verify the GPU state.
// Same idea as lvcu::HostGraph (Part 1), plus the full adjacency, so that storage
// compaction can be checked neighbor by neighbor, not only by degree.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

#include "lvcu/HostUtils.h"

namespace lvcc {

class RefGraph {
public:
  explicit RefGraph(const lvcu::EdgeList &G) : N(G.N) {
    Keys.reserve(G.U.size());
    for (size_t I = 0; I < G.U.size(); ++I)
      if (G.U[I] != G.V[I])
        Keys.push_back(Key(G.U[I], G.V[I]));
    std::sort(Keys.begin(), Keys.end());
    Keys.erase(std::unique(Keys.begin(), Keys.end()), Keys.end());
  }

  void Apply(const lvcu::Batch &B) {
    std::vector<uint64_t> Del = ToKeys(B.DelU, B.DelV), Ins = ToKeys(B.InsU, B.InsV);
    std::vector<uint64_t> Tmp;
    Tmp.reserve(Keys.size() + Ins.size());
    std::set_difference(Keys.begin(), Keys.end(), Del.begin(), Del.end(), std::back_inserter(Tmp));
    Keys.clear();
    std::set_union(Tmp.begin(), Tmp.end(), Ins.begin(), Ins.end(), std::back_inserter(Keys));
  }

  uint64_t CountConflicts(const std::vector<uint32_t> &Color) const {
    uint64_t Bad = 0;
    for (uint64_t K : Keys)
      Bad += (Color[K / N] == Color[K % N]);
    return Bad;
  }

  std::vector<uint32_t> Degrees() const {
    std::vector<uint32_t> D(N, 0);
    for (uint64_t K : Keys) {
      ++D[K / N];
      ++D[K % N];
    }
    return D;
  }

  // CSR of both directions; every neighbor list comes out sorted, because keys are
  // sorted by (low, high): a vertex first receives its lower neighbors in increasing
  // order, then its higher neighbors in increasing order.
  void Adjacency(std::vector<uint64_t> &Off, std::vector<uint32_t> &Nbr) const {
    std::vector<uint32_t> D = Degrees();
    Off.assign(N + 1, 0);
    for (uint64_t V = 0; V < N; ++V)
      Off[V + 1] = Off[V] + D[V];
    Nbr.assign(Off[N], 0);
    std::vector<uint64_t> Pos(Off.begin(), Off.end() - 1);
    for (uint64_t K : Keys) {
      uint64_t A = K / N, B = K % N;
      Nbr[Pos[A]++] = static_cast<uint32_t>(B);
      Nbr[Pos[B]++] = static_cast<uint32_t>(A);
    }
  }

  uint64_t NumEdges() const { return Keys.size(); }

private:
  uint64_t Key(uint32_t A, uint32_t B) const {
    return static_cast<uint64_t>(std::min(A, B)) * N + std::max(A, B);
  }
  std::vector<uint64_t> ToKeys(const std::vector<uint32_t> &U, const std::vector<uint32_t> &V) const {
    std::vector<uint64_t> K;
    K.reserve(U.size());
    for (size_t I = 0; I < U.size(); ++I)
      if (U[I] != V[I])
        K.push_back(Key(U[I], V[I]));
    std::sort(K.begin(), K.end());
    K.erase(std::unique(K.begin(), K.end()), K.end());
    return K;
  }

  uint64_t N;
  std::vector<uint64_t> Keys;
};

} // namespace lvcc
