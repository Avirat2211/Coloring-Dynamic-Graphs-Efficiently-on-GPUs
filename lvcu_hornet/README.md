# LVCU on Hornet

The same LVCU algorithm as Part 1 (`../lvcu`), with the graph stored in **Hornet** (Busato, Green, Bombieri, Bader, HPEC 2018; github.com/hornet-gt/hornet, commit `2441ccab`, July 2019). The driver mirrors `../lvcu/src/lvcu_meerkat.cu`: same algorithm code, batch files, per-batch sequence, CSV and `--verify` checks. Results for all storages are in `../storage_compare`.

## Hornet in short

- Every vertex owns one contiguous edge block whose capacity is a power of two. Blocks are carved out of large "block arrays" that Hornet manages on the GPU.
- **Batch insert** appends into the block; a vertex that no longer fits moves to a block twice as large.
- **Batch erase** fills deleted slots with the block's last entries (no tombstones); a vertex moves to a smaller block when its degree drops to half the capacity.
- So the adjacency is always compact and contiguous, like a CSR row: `HornetView` reads `vertex(v).neighbor_ptr()[0 .. degree)`.

## Getting it to run on CUDA 13 / sm_86

Hornet targets CUDA 9–10 on Pascal/Volta, and its own CMake only knows sm_60/70, uses `-Werror` and a bundled CUB 1.8. We do not use that CMake. `CMakeLists.txt` compiles only what the dynamic graph needs (6 xlib sources plus headers), against CUDA's own CUB.

Build-only changes, with no source edits:
- `include/lvcu_hornet/HornetCompat.h`, force-included with `-include`:
  - headers that no longer arrive transitively (`<ostream>`, `thrust/host_vector.h`, ...);
  - `thrust::identity<T>`, which CCCL 3 removed;
  - `xlib::DeviceProp` entries for sm_75–90 (xlib static-asserts on anything newer than Volta).

Source changes, in `patches/hornet.patch` (applied by `tools/fetch_hornet.sh`):

| file | change | why |
|---|---|---|
| `xlib/src/Device/Util/CudaUtil.cpp` | use `cudaDevAttrClockRate` | `cudaDeviceProp::clockRate` was removed in CUDA 13 |
| `xlib/src/Device/Primitives/CubWrapper.cu` | compile out `CubSpMV` | `cub::DeviceSpmv` was removed in CCCL 3; not used by the data structure |
| `xlib/src/Device/Primitives/CubWrapper.cu` | `CubInclusiveMax::initialize` allocates `temp_storage_bytes`, not the member `_temp_storage_bytes` (0) | **bug:** with assertions off, the scan buffer was null, cub treated the call as a size query, and the max-scan used by erase never ran |
| `hornet/include/Core/BatchUpdate/BatchUpdate.i.cuh` | reset `realloc_sources_count_buffer` before each use | **bug:** the counter was never zeroed, so reusing a `BatchUpdate` (its public `reset()`) appended past the end of `realloc_sources` (found by compute-sanitizer) |
| same file | size `vertex_access[0/1]` as `_nE + 1` | **bug:** `move_adjacency_lists` scans `count + 1` entries of them, which read one past the end when every source in the batch is reallocated |
| same file | `remove_graph_duplicates` scans `_nE + 1` flags, not `_nE` | **bug:** the last flag kept its fill value 1 and became the new edge count, so with `removeGraphDuplicates` on (`--dedup`) only one edge of every insertion batch was inserted. It looked 30% faster than without dedup; `--verify` showed the missing edges |
| `xlib/include/Device/Util/impl/DeviceProperties.i.cuh` | host-side `smem_per_block` rounds per thread like the device side | **bug, the one that mattered:** load-balanced kernels size the grid with the host formula and split the work with the device formula. They agree on 64/96 KB-per-SM GPUs (Pascal, Volta). On sm_86 (100 KB) the host assumed 1600 items per block, the device processed 1536, so the last ~4% of erase's "locate" work was skipped: vertices near the end kept deleted edges or lost live ones |

Before the device-property fix:
- `--verify` failed on every deletion stream (`tiny_del` from batch 6, `dense` from batch 0);
- the failing vertices had the right degree but wrong neighbor sets.

After it, all checks pass: `tiny`, `tiny_del`, `tiny_ins`, `dense`, YouTube 100K/50% with full neighbor-set checks, and compute-sanitizer memcheck on `dense`.

## Build and run

```bash
tools/fetch_hornet.sh                 # clone at 2441ccab and apply the patch (already done here)
cmake -S . -B build && cmake --build build -j
build/lvcu_hornet <graph> <batch-prefix> <numBatches> [--dedup] [--itr-max K] [--palette-base J] [--verify] [--compare-static]
```

Usage notes:
- Hornet initializes from a host CSR; `build_ms` includes the copy to the GPU.
- One `BatchUpdate` object is reused for every batch, so only the first batch pays for its allocations. `reset()` copies the batch into Hornet's own buffers and is timed as part of the update, since that is the cost of using Hornet's API.
- Inserts run with `removeGraphDuplicates=false` by default, because our batches never insert an existing edge. `--dedup` turns it on; Meerkat always deduplicates.
