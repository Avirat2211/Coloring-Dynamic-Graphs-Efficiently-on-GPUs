cmake_minimum_required(VERSION 3.18)

# LVCU on cuSTINGER. Reuses the Part 1 algorithm (../lvcu/include) and the Part 2
# verification helpers (../lvcu_compact/include), both read-only.
#
# cuSTINGER and its stx-btree dependency are cloned at fixed commits into third_party/
# (tools/fetch_custinger.sh) with patches/custinger.patch applied. cuSTINGER's own CMake
# (FindCUDA, sm_35-60, C++11) is not used. As in its own build, *.cpp files are compiled
# by the host compiler and *.cu files by nvcc; C++17 is needed by CUDA 13's Thrust, and
# memoryManager.cpp gets <cmath> force-included (old GCC pulled it in transitively).
#
# GPU architecture: defaults to the GPU in this machine; override with
# -DCMAKE_CUDA_ARCHITECTURES=80 (A100), 86 (RTX 30xx), 90 (H100), ...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 80)
  endif()
endif()

project(lvcu_custinger LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LVCU_PART1_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lvcu" CACHE PATH "Part 1 folder (read-only)")
set(LVCU_PART2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lvcu_compact" CACHE PATH "Part 2 folder (read-only)")
set(CUSTINGER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/custinger" CACHE PATH "cuSTINGER checkout (patched)")
set(STX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stx-btree" CACHE PATH "stx-btree checkout")
foreach(F "${LVCU_PART1_DIR}/include/lvcu/LVCUKernels.cuh" "${LVCU_PART2_DIR}/include/lvcc/GraphChecks.cuh"
          "${CUSTINGER_DIR}/include/cuStinger.hpp" "${STX_DIR}/include/stx/btree.h")
  if(NOT EXISTS "${F}")
    message(FATAL_ERROR "Missing ${F} (for cuSTINGER run tools/fetch_custinger.sh)")
  endif()
endforeach()

add_library(custinger_core STATIC
  "${CUSTINGER_DIR}/src/cuStinger.cpp"
  "${CUSTINGER_DIR}/src/cuStinger.cu"
  "${CUSTINGER_DIR}/src/update.cpp"
  "${CUSTINGER_DIR}/src/update.cu"
  "${CUSTINGER_DIR}/src/cuStingerInsertions.cpp"
  "${CUSTINGER_DIR}/src/cuStingerInsertions.cu"
  "${CUSTINGER_DIR}/src/cuStingerDeletions.cu"
  "${CUSTINGER_DIR}/src/memoryManager.cpp"
  "${CUSTINGER_DIR}/src/alloc.cu")
target_include_directories(custinger_core SYSTEM PUBLIC "${CUSTINGER_DIR}/include" "${STX_DIR}/include")
target_include_directories(custinger_core SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS}
  "${CUDAToolkit_INCLUDE_DIRS}/cccl")
target_link_libraries(custinger_core PUBLIC CUDA::cudart)
target_compile_options(custinger_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-w -include cmath>
  $<$<COMPILE_LANGUAGE:CUDA>:-w>)

add_executable(lvcu_custinger src/lvcu_custinger.cu)
target_link_libraries(lvcu_custinger PRIVATE custinger_core)
target_include_directories(lvcu_custinger PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include" "${LVCU_PART1_DIR}/include" "${LVCU_PART2_DIR}/include")
target_compile_options(lvcu_custinger PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda -lineinfo>)
