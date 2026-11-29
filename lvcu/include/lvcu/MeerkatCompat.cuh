// Compatibility shims that let the unmodified Meerkat/SlabHash sources build with
// recent CUDA toolkits. Include before any Meerkat header.
#pragma once

#include <cuda_runtime.h>

// SlabHash calls atomicCAS on uint64_t*, which is `unsigned long *` on LP64 Linux.
// CUDA only provides the `unsigned long long` overload; forward to it.
static_assert(sizeof(unsigned long) == sizeof(unsigned long long), "LP64 expected");
__device__ __forceinline__ unsigned long atomicCAS(unsigned long *Address, unsigned long Compare,
                                                   unsigned long Value) {
  return static_cast<unsigned long>(atomicCAS(reinterpret_cast<unsigned long long *>(Address),
                                              static_cast<unsigned long long>(Compare),
                                              static_cast<unsigned long long>(Value)));
}
