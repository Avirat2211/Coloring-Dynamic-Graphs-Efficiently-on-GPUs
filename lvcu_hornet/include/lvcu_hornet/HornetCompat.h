// Force-included (nvcc -include) before any Hornet header. Hornet (2019) was written
// for CUDA 9-10; on CUDA 13 (CCCL 3) it relies on headers that no longer arrive
// transitively and on thrust::identity, which CCCL 3 removed. Everything needed to
// build the unmodified Hornet sources is here, so the library itself stays byte-identical.
#pragma once

#include <ostream>
#include <thrust/device_vector.h>
#include <thrust/gather.h>
#include <thrust/host_vector.h>

#if !defined(LVCU_HORNET_NO_IDENTITY_SHIM)
namespace thrust {
// thrust::identity<T>, as in Thrust 1.x (removed in CCCL 3.0).
template <typename T = void> struct identity {
  __host__ __device__ constexpr const T &operator()(const T &X) const { return X; }
};
} // namespace thrust
#endif

// xlib::DeviceProp lists GPUs only up to Volta (sm_70) and static_asserts on anything
// newer. Explicit specializations for newer GPUs, declared before xlib defines the
// primary template (legal: the primary is declared first). SMEM_PER_SM is the shared
// memory per SM (CUDA programming guide). RBLOCKS_PER_SM is 32 for every GPU on purpose:
// xlib's host-side DeviceProperty hard-codes 32 for compute capability >= 5, and the
// host and device formulas must agree, since the host sizes grids with one and the
// kernels split work with the other (see patches/hornet.patch).
namespace xlib {
template <int CUDA_ARCH> struct DeviceProp;
template <> struct DeviceProp<750> { static const unsigned SMEM_PER_SM = 65536, RBLOCKS_PER_SM = 32; };
template <> struct DeviceProp<800> { static const unsigned SMEM_PER_SM = 167936, RBLOCKS_PER_SM = 32; };
template <> struct DeviceProp<860> { static const unsigned SMEM_PER_SM = 102400, RBLOCKS_PER_SM = 32; };
template <> struct DeviceProp<870> { static const unsigned SMEM_PER_SM = 167936, RBLOCKS_PER_SM = 32; };
template <> struct DeviceProp<890> { static const unsigned SMEM_PER_SM = 102400, RBLOCKS_PER_SM = 32; };
template <> struct DeviceProp<900> { static const unsigned SMEM_PER_SM = 233472, RBLOCKS_PER_SM = 32; };
} // namespace xlib
