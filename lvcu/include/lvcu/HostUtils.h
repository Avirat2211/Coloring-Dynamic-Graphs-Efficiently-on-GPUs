// Host-side helpers shared by every LVCU driver: fast readers for the files written
// by tools/gen_batches.py, and an independent edge set used to verify colorings.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace lvcu {

// Reads all unsigned integers of a text file, in order.
inline std::vector<uint64_t> ReadAllUInts(const std::string &Path) {
  std::FILE *F = std::fopen(Path.c_str(), "rb");
  if (!F)
    throw std::runtime_error("cannot open " + Path);
  std::fseek(F, 0, SEEK_END);
  long Size = std::ftell(F);
  std::fseek(F, 0, SEEK_SET);
  std::vector<char> Buf(static_cast<size_t>(Size));
  size_t Got = std::fread(Buf.data(), 1, Buf.size(), F);
  std::fclose(F);
  if (Got != Buf.size())
    throw std::runtime_error("short read on " + Path);

  std::vector<uint64_t> Out;
  Out.reserve(Buf.size() / 8);
  uint64_t Cur = 0;
  bool InNum = false;
  for (char C : Buf) {
    if (C >= '0' && C <= '9') {
      Cur = Cur * 10 + static_cast<uint64_t>(C - '0');
      InNum = true;
    } else if (InNum) {
      Out.push_back(Cur);
      Cur = 0;
      InNum = false;
    }
  }
  if (InNum)
    Out.push_back(Cur);
  return Out;
}

struct EdgeList {
  uint32_t N = 0;
  std::vector<uint32_t> U, V; // each undirected edge once
};

// "<N> <M>" then M lines "u v".
inline EdgeList ReadGraphFile(const std::string &Path) {
  std::vector<uint64_t> Nums = ReadAllUInts(Path);
  if (Nums.size() < 2)
    throw std::runtime_error("bad graph file " + Path);
  EdgeList G;
  G.N = static_cast<uint32_t>(Nums[0]);
  uint64_t M = Nums[1];
  if (Nums.size() < 2 + 2 * M)
    throw std::runtime_error("graph file " + Path + " has fewer edges than its header says");
  G.U.resize(M);
  G.V.resize(M);
  for (uint64_t I = 0; I < M; ++I) {
    G.U[I] = static_cast<uint32_t>(Nums[2 + 2 * I]);
    G.V[I] = static_cast<uint32_t>(Nums[3 + 2 * I]);
    if (G.U[I] >= G.N || G.V[I] >= G.N)
      throw std::runtime_error("vertex id out of range in " + Path);
  }
  return G;
}

struct Batch {
  std::vector<uint32_t> DelU, DelV, InsU, InsV;
};

// "<nDel> <nIns>" then nDel lines "u v" then nIns lines "u v".
inline Batch ReadBatchFile(const std::string &Path, uint32_t N) {
  std::vector<uint64_t> Nums = ReadAllUInts(Path);
  if (Nums.size() < 2)
    throw std::runtime_error("bad batch file " + Path);
  uint64_t ND = Nums[0], NI = Nums[1];
  if (Nums.size() < 2 + 2 * (ND + NI))
    throw std::runtime_error("batch file " + Path + " is truncated");
  Batch B;
  size_t P = 2;
  auto Take = [&](uint64_t Count, std::vector<uint32_t> &A, std::vector<uint32_t> &C) {
    A.resize(Count);
    C.resize(Count);
    for (uint64_t I = 0; I < Count; ++I, P += 2) {
      A[I] = static_cast<uint32_t>(Nums[P]);
      C[I] = static_cast<uint32_t>(Nums[P + 1]);
      if (A[I] >= N || C[I] >= N)
        throw std::runtime_error("vertex id out of range in " + Path);
    }
  };
  Take(ND, B.DelU, B.DelV);
  Take(NI, B.InsU, B.InsV);
  return B;
}

// [U;V] and [V;U]: both directions of every edge, for directed storage.
inline void Symmetrize(const std::vector<uint32_t> &U, const std::vector<uint32_t> &V,
                       std::vector<uint32_t> &Src, std::vector<uint32_t> &Dst) {
  Src.assign(U.begin(), U.end());
  Src.insert(Src.end(), V.begin(), V.end());
  Dst.assign(V.begin(), V.end());
  Dst.insert(Dst.end(), U.begin(), U.end());
}

// Independent reference copy of the undirected edge set (sorted keys lo*N+hi).
class HostGraph {
public:
  HostGraph(const EdgeList &G) : N(G.N) {
    Keys.reserve(G.U.size());
    for (size_t I = 0; I < G.U.size(); ++I)
      if (G.U[I] != G.V[I])
        Keys.push_back(Key(G.U[I], G.V[I]));
    std::sort(Keys.begin(), Keys.end());
    Keys.erase(std::unique(Keys.begin(), Keys.end()), Keys.end());
  }

  void Apply(const Batch &B) {
    std::vector<uint64_t> Del = ToKeys(B.DelU, B.DelV), Ins = ToKeys(B.InsU, B.InsV);
    std::vector<uint64_t> Tmp;
    Tmp.reserve(Keys.size());
    std::set_difference(Keys.begin(), Keys.end(), Del.begin(), Del.end(), std::back_inserter(Tmp));
    Keys.clear();
    std::set_union(Tmp.begin(), Tmp.end(), Ins.begin(), Ins.end(), std::back_inserter(Keys));
  }

  // Number of edges whose endpoints share a color.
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

} // namespace lvcu
