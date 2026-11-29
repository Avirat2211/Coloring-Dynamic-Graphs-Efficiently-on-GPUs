cmake_minimum_required(VERSION 3.18)

# GPU architecture: defaults to the GPU in this machine. Override for another GPU,
# e.g. -DCMAKE_CUDA_ARCHITECTURES=80 (A100), 70 (V100), 86 (RTX 30xx), 90 (H100).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 80)
  endif()
endif()

project(lvcu LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The cloned Meerkat repo is used read-only, straight from its own folder.
set(MEERKAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Meerkat" CACHE PATH "Path to the Meerkat checkout")
if(NOT EXISTS "${MEERKAT_DIR}/SlabHash/src/slab_hash.cuh")
  message(FATAL_ERROR "SlabHash not found under ${MEERKAT_DIR}. Run:\n"
    "  git -C ${MEERKAT_DIR} -c url.\"https://github.com/\".insteadOf=\"git@github.com:\" "
    "submodule update --init --recursive SlabHash")
endif()

# Meerkat slab allocator size (allocated up front): 2^LOG_MEMBLOCKS * 1024 slabs * 128 B
# per super block. Default 9/48 = ~3 GB, Meerkat's own default. Use e.g. 16 super blocks
# (~1 GB) for small tests on a 4 GB GPU.
set(LVCU_ALLOC_LOG_MEMBLOCKS 9 CACHE STRING "log2(memory blocks per super block)")
set(LVCU_ALLOC_SUPERBLOCKS 48 CACHE STRING "number of super blocks")

add_executable(lvcu_meerkat src/lvcu_meerkat.cu)
target_include_directories(lvcu_meerkat PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(lvcu_meerkat SYSTEM PRIVATE
  "${MEERKAT_DIR}/include"
  "${MEERKAT_DIR}/SlabHash/src"
  "${MEERKAT_DIR}/SlabHash/SlabAlloc/src")
target_compile_definitions(lvcu_meerkat PRIVATE
  THRUST_IGNORE_CUB_VERSION_CHECK
  LVCU_ALLOC_LOG_MEMBLOCKS=${LVCU_ALLOC_LOG_MEMBLOCKS}
  LVCU_ALLOC_SUPERBLOCKS=${LVCU_ALLOC_SUPERBLOCKS})
target_compile_options(lvcu_meerkat PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda -lineinfo>)
