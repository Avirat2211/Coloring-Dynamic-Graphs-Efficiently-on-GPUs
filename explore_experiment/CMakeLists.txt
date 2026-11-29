cmake_minimum_required(VERSION 3.18)

# Experiment driver (E2-E5), compiled once per graph storage from src/xe_driver.cu:
#   xe_csr, xe_hornet, xe_custinger, xe_meerkat
# Everything else is used read-only from the sibling folders:
#   ../lvcu (algorithm, Meerkat view), ../lvcu_compact (verification), ../lvcu_csr,
#   ../lvcu_hornet (+ its patched third_party/hornet), ../lvcu_custinger (+ third_party),
#   ../Meerkat.
#
# GPU architecture: defaults to this machine's GPU; override with
# -DCMAKE_CUDA_ARCHITECTURES=80 (A100), 86 (RTX 30xx), 90 (H100), ...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 80)
  endif()
endif()

project(explore_experiment LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(TOP "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(HORNET_DIR "${TOP}/lvcu_hornet/third_party/hornet")
set(CUSTINGER_DIR "${TOP}/lvcu_custinger/third_party/custinger")
set(STX_DIR "${TOP}/lvcu_custinger/third_party/stx-btree")
set(MEERKAT_DIR "${TOP}/Meerkat")

# Meerkat slab pool, as in Parts 1 and 2: 9/48 = ~3 GB (default), 9/16 = ~1 GB (4 GB GPUs).
set(LVCU_ALLOC_LOG_MEMBLOCKS 9 CACHE STRING "log2(memory blocks per super block)")
set(LVCU_ALLOC_SUPERBLOCKS 48 CACHE STRING "number of super blocks")

set(COMMON_INCLUDES
  "${CMAKE_CURRENT_SOURCE_DIR}/include" "${TOP}/lvcu/include" "${TOP}/lvcu_compact/include")

function(xe_target NAME DEFINE)
  add_executable(${NAME} src/xe_driver.cu)
  target_compile_definitions(${NAME} PRIVATE ${DEFINE})
  target_include_directories(${NAME} PRIVATE ${COMMON_INCLUDES})
  target_compile_options(${NAME} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda -lineinfo>)
endfunction()

# --- CSR -------------------------------------------------------------------------------
xe_target(xe_csr XE_BACKEND_CSR)
target_include_directories(xe_csr PRIVATE "${TOP}/lvcu_csr/include")

# --- Meerkat ---------------------------------------------------------------------------
xe_target(xe_meerkat XE_BACKEND_MEERKAT)
target_include_directories(xe_meerkat SYSTEM PRIVATE
  "${MEERKAT_DIR}/include" "${MEERKAT_DIR}/SlabHash/src" "${MEERKAT_DIR}/SlabHash/SlabAlloc/src")
target_compile_definitions(xe_meerkat PRIVATE THRUST_IGNORE_CUB_VERSION_CHECK
  LVCU_ALLOC_LOG_MEMBLOCKS=${LVCU_ALLOC_LOG_MEMBLOCKS} LVCU_ALLOC_SUPERBLOCKS=${LVCU_ALLOC_SUPERBLOCKS})

# --- Hornet (same build recipe as ../lvcu_hornet/CMakeLists.txt) ------------------------
set(HORNET_COMPAT "${TOP}/lvcu_hornet/include/lvcu_hornet/HornetCompat.h")
set(HORNET_CUDA_FLAGS --expt-extended-lambda --expt-relaxed-constexpr -include "${HORNET_COMPAT}" -w)
set(XLIB_SRCS
  "${HORNET_DIR}/xlib/src/Device/Primitives/CubWrapper.cu"
  "${HORNET_DIR}/xlib/src/Device/Util/CudaUtil.cpp"
  "${HORNET_DIR}/xlib/src/Device/Util/DeviceProperties.cpp"
  "${HORNET_DIR}/xlib/src/Device/Util/SafeCudaAPI.cpp"
  "${HORNET_DIR}/xlib/src/Host/PrintExt.cpp"
  "${HORNET_DIR}/xlib/src/Host/FileUtil.cpp")
set_source_files_properties(${XLIB_SRCS} PROPERTIES LANGUAGE CUDA)
add_library(xe_hornet_xlib STATIC ${XLIB_SRCS})
xe_target(xe_hornet XE_BACKEND_HORNET)
target_include_directories(xe_hornet PRIVATE "${TOP}/lvcu_hornet/include")
target_link_libraries(xe_hornet PRIVATE xe_hornet_xlib)
foreach(T xe_hornet_xlib xe_hornet)
  target_include_directories(${T} SYSTEM PRIVATE
    "${HORNET_DIR}/hornet/include" "${HORNET_DIR}/xlib/include" "${HORNET_DIR}/primitives"
    "${HORNET_DIR}/externals/cpp-btree-master")
  target_compile_definitions(${T} PRIVATE CUB_WRAPPER)
  target_compile_options(${T} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HORNET_CUDA_FLAGS}>)
endforeach()

# --- cuSTINGER (same build recipe as ../lvcu_custinger/CMakeLists.txt) -----------------
add_library(xe_custinger_core STATIC
  "${CUSTINGER_DIR}/src/cuStinger.cpp" "${CUSTINGER_DIR}/src/cuStinger.cu"
  "${CUSTINGER_DIR}/src/update.cpp" "${CUSTINGER_DIR}/src/update.cu"
  "${CUSTINGER_DIR}/src/cuStingerInsertions.cpp" "${CUSTINGER_DIR}/src/cuStingerInsertions.cu"
  "${CUSTINGER_DIR}/src/cuStingerDeletions.cu" "${CUSTINGER_DIR}/src/memoryManager.cpp"
  "${CUSTINGER_DIR}/src/alloc.cu")
target_include_directories(xe_custinger_core SYSTEM PUBLIC "${CUSTINGER_DIR}/include" "${STX_DIR}/include")
target_include_directories(xe_custinger_core SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS}
  "${CUDAToolkit_INCLUDE_DIRS}/cccl")
target_link_libraries(xe_custinger_core PUBLIC CUDA::cudart)
target_compile_options(xe_custinger_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-w -include cmath> $<$<COMPILE_LANGUAGE:CUDA>:-w>)
xe_target(xe_custinger XE_BACKEND_CUSTINGER)
target_include_directories(xe_custinger PRIVATE "${TOP}/lvcu_custinger/include")
target_link_libraries(xe_custinger PRIVATE xe_custinger_core)
