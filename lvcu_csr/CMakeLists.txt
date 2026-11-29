cmake_minimum_required(VERSION 3.18)

# LVCU on a dynamic CSR. Reuses the Part 1 algorithm (../lvcu/include) and the Part 2
# verification helpers (../lvcu_compact/include), both read-only.
#
# GPU architecture: defaults to the GPU in this machine. Override for another GPU,
# e.g. -DCMAKE_CUDA_ARCHITECTURES=80 (A100), 70 (V100), 86 (RTX 30xx), 90 (H100).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 80)
  endif()
endif()

project(lvcu_csr LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LVCU_PART1_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lvcu" CACHE PATH "Part 1 folder (read-only)")
set(LVCU_PART2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lvcu_compact" CACHE PATH "Part 2 folder (read-only)")
foreach(F "${LVCU_PART1_DIR}/include/lvcu/LVCUKernels.cuh" "${LVCU_PART2_DIR}/include/lvcc/GraphChecks.cuh")
  if(NOT EXISTS "${F}")
    message(FATAL_ERROR "Missing ${F}")
  endif()
endforeach()

add_executable(lvcu_csr src/lvcu_csr.cu)
target_include_directories(lvcu_csr PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${LVCU_PART1_DIR}/include"
  "${LVCU_PART2_DIR}/include")
target_compile_options(lvcu_csr PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda -lineinfo>)
