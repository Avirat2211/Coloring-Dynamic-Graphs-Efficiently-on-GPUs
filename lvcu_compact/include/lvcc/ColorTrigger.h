// When to run color compaction. Evaluated once per batch, after LVCU's Resolve.
//
//   none        never
//   every:K     every K batches
//   maxdeg[:R]  when the max degree drops to R * (highest max degree since the last
//               compaction); default R = 0.5, i.e. "the degree of the graph halved"
//   avgdeg[:R]  the same rule on the average degree (= on the edge count, n is fixed)
//
// The reference is a high-water mark: insertions that raise the degree raise it too,
// and a compaction resets it to the current value. Under deletions only, maxdeg:0.5
// fires at most log2(initial max degree) times.
#pragma once

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace lvcc {

class ColorTrigger {
public:
  enum class Kind { None, Every, MaxDeg, AvgDeg };

  static ColorTrigger Parse(const std::string &Spec) {
    ColorTrigger T;
    std::string Name = Spec, Arg;
    if (size_t Colon = Spec.find(':'); Colon != std::string::npos) {
      Name = Spec.substr(0, Colon);
      Arg = Spec.substr(Colon + 1);
    }
    if (Name == "none") {
      T.K = Kind::None;
    } else if (Name == "every") {
      T.K = Kind::Every;
      T.EveryK = Arg.empty() ? 1u : static_cast<uint32_t>(std::stoul(Arg));
      if (T.EveryK == 0)
        throw std::invalid_argument("every:K needs K >= 1");
    } else if (Name == "maxdeg" || Name == "avgdeg") {
      T.K = (Name == "maxdeg") ? Kind::MaxDeg : Kind::AvgDeg;
      T.Ratio = Arg.empty() ? 0.5 : std::stod(Arg);
      if (!(T.Ratio > 0.0 && T.Ratio < 1.0))
        throw std::invalid_argument("ratio must be in (0, 1)");
    } else {
      throw std::invalid_argument("unknown color trigger '" + Spec + "'");
    }
    return T;
  }

  Kind GetKind() const { return K; }
  bool NeedsMaxDegree() const { return K == Kind::MaxDeg; }

  std::string Describe() const {
    char Buf[64];
    switch (K) {
    case Kind::None:
      return "none";
    case Kind::Every:
      std::snprintf(Buf, sizeof(Buf), "every:%u", EveryK);
      return Buf;
    case Kind::MaxDeg:
    case Kind::AvgDeg:
      std::snprintf(Buf, sizeof(Buf), "%s:%.3g", K == Kind::MaxDeg ? "maxdeg" : "avgdeg", Ratio);
      return Buf;
    }
    return "?";
  }

  // Call once after the initial coloring.
  void Init(uint64_t MaxDegree, uint64_t NumEdges) { Ref = Metric(MaxDegree, NumEdges); }

  // Call after every batch; returns true if compaction should run now.
  bool Check(uint64_t MaxDegree, uint64_t NumEdges) {
    ++SinceLast;
    bool Fire = false;
    switch (K) {
    case Kind::None:
      break;
    case Kind::Every:
      Fire = SinceLast >= EveryK;
      break;
    case Kind::MaxDeg:
    case Kind::AvgDeg: {
      uint64_t Now = Metric(MaxDegree, NumEdges);
      Ref = Now > Ref ? Now : Ref;
      Fire = Ref > 0 && static_cast<double>(Now) <= Ratio * static_cast<double>(Ref);
      if (Fire)
        Ref = Now;
      break;
    }
    }
    if (Fire)
      SinceLast = 0;
    return Fire;
  }

  uint64_t Reference() const { return Ref; }

private:
  uint64_t Metric(uint64_t MaxDegree, uint64_t NumEdges) const {
    return K == Kind::MaxDeg ? MaxDegree : NumEdges;
  }

  Kind K = Kind::None;
  uint32_t EveryK = 1;
  double Ratio = 0.5;
  uint64_t Ref = 0;
  uint32_t SinceLast = 0;
};

} // namespace lvcc
