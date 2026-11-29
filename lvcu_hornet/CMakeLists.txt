cmake_minimum_required(VERSION 3.18)

# LVCU on Hornet. Reuses the Part 1 algorithm (../lvcu/include) and the Part 2
# verification helpers (../lvcu_compact/include), both read-only.
#
# Hornet is cloned at a fixed commit into third_party/hornet (tools/fetch_hornet.sh)
# with patches/hornet.patch applied. Hornet's own CMake (sm_60/70 only, -Werror, bundled
# CUB 1.8) is not used: we compile only what the dynamic graph needs, against CUDA's own
# CUB, with include/lvcu_hornet/HornetCompat.h force-included.
#
# GPU architecture: defaults to the GPU in this machine. Override for another GPU,
# e.g. -DCMAKE_CUDA_ARCHITECTURES=80 (A100), 86 (RTX 30xx), 90 (H100). Hornet needs sm_75+
# here (HornetCompat.h adds the device properties for 75/80/86/87/89/90).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 80)
  endif()
endif()

project(lvcu_hornet LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LVCU_PART1_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lvcu" CACHE PATH "Part 1 folder (read-only)")
set(LVCU_PART2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lvcu_compact" CACHE PATH "Part 2 folder (read-only)")
set(HORNET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/hornet" CACHE PATH "Hornet checkout (patched)")
foreach(F "${LVCU_PART1_DIR}/include/lvcu/LVCUKernels.cuh" "${LVCU_PART2_DIR}/include/lvcc/GraphChecks.cuh"
          "${HORNET_DIR}/hornet/include/Core/Hornet.cuh")
  if(NOT EXISTS "${F}")
    message(FATAL_ERROR "Missing ${F} (for Hornet run tools/fetch_hornet.sh)")
  endif()
endforeach()

set(HORNET_COMPAT "${CMAKE_CURRENT_SOURCE_DIR}/include/lvcu_hornet/HornetCompat.h")
set(HORNET_CUDA_FLAGS
  --expt-extended-lambda --expt-relaxed-constexpr -include "${HORNET_COMPAT}" -w)

# The parts of xlib that the Hornet data structure links against.
set(XLIB_SRCS
  "${HORNET_DIR}/xlib/src/Device/Primitives/CubWrapper.cu"
  "${HORNET_DIR}/xlib/src/Device/Util/CudaUtil.cpp"
  "${HORNET_DIR}/xlib/src/Device/Util/DeviceProperties.cpp"
  "${HORNET_DIR}/xlib/src/Device/Util/SafeCudaAPI.cpp"
  "${HORNET_DIR}/xlib/src/Host/PrintExt.cpp"
  "${HORNET_DIR}/xlib/src/Host/FileUtil.cpp")
set_source_files_properties(${XLIB_SRCS} PROPERTIES LANGUAGE CUDA)
add_library(hornet_xlib STATIC ${XLIB_SRCS})

foreach(T hornet_xlib lvcu_hornet)
  if(T STREQUAL "lvcu_hornet")
    add_executable(lvcu_hornet src/lvcu_hornet.cu)
    target_link_libraries(lvcu_hornet PRIVATE hornet_xlib)
    target_include_directories(lvcu_hornet PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include" "${LVCU_PART1_DIR}/include" "${LVCU_PART2_DIR}/include")
  endif()
  target_include_directories(${T} SYSTEM PRIVATE
    "${HORNET_DIR}/hornet/include" "${HORNET_DIR}/xlib/include" "${HORNET_DIR}/primitives"
    "${HORNET_DIR}/externals/cpp-btree-master")
  target_compile_definitions(${T} PRIVATE CUB_WRAPPER)
  target_compile_options(${T} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HORNET_CUDA_FLAGS} -lineinfo>)
endforeach()
