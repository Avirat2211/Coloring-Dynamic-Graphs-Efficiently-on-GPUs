# LVCU on cuSTINGER

The same LVCU algorithm as Part 1 (`../lvcu`), with the graph stored in **cuSTINGER** (Green & Bader, HPEC 2016; github.com/cuStinger/cuStinger, commit `4da3e99f`, January 2019; Hornet is its successor from the same group). The driver mirrors `../lvcu/src/lvcu_meerkat.cu`. Results for all storages are in `../storage_compare`.

## cuSTINGER in short

- Every vertex owns one contiguous edge array with spare room: 1.5× its initial degree.
- Arrays are allocated by a host-side memory manager in large blocks (an stx B+-tree of blocks).
- Reading a neighbor list chases pointers: graph → vertex table → `adj[v]` → `dst[]`.

**Insertion** (`edgeInsertions`):
1. Sweep 1 appends wherever the array has room.
2. The updates that did not fit go back to the host. A hash map finds the vertices that overflowed.
3. The host allocates 1.5× bigger arrays, **copies the whole per-vertex table to the host and back**, and moves those adjacencies.
4. Sweep 2 appends the rest.

All of this is part of the design and is timed in `t_graph_ins`. Building cuSTINGER's batch object (a host array plus its device copy) is not timed, like the batch upload in the other drivers.

**Deletion** (`edgeDeletions`):
1. Sweep 1 scans the vertex's array for the edge (one 32-thread block per update) and marks it.
2. Sweep 2 fills each hole with a live entry from the end of the array and shrinks the degree.

## Getting it to run on CUDA 13 / sm_86

Build-only changes, with no source edits:
- cuSTINGER's CMake (FindCUDA, sm_35–60, C++11) is not used.
- As in its own build, `*.cpp` files go to the host compiler and `*.cu` files to nvcc.
- C++17 is required by CUDA 13's Thrust.
- `<cmath>` is force-included for `memoryManager.cpp`, which relied on old GCC including it transitively.
- stx-btree is cloned at `eff5e369`.

Source changes, in `patches/custinger.patch` (applied by `tools/fetch_custinger.sh`):

| file | change | why |
|---|---|---|
| `src/update.cu` | compile out `testmgpusort()` and the moderngpu include | a test function, never called; avoids needing moderngpu |
| `src/cuStingerDeletions.cu` | **deletion sweep 2 replaced** by `lvcuCompactAfterDeletes`. Same rule (holes filled with live entries from the end of the array, then the degree shrinks), done per vertex by one warp: rank the holes in `[0, used-k)` and the live entries in `[used-k, used)` and pair them. The original kernel stays in the file, unused. Sweep 1 and the whole insertion path are unchanged. | the original sweep 2 does not work on current GPUs; see below |

Problems in the original deletion sweep 2:
1. **It hangs on sm_86.** `__syncthreads()` sits inside a loop that the threads of a block leave at different iterations. That is undefined with independent thread scheduling (sm_70+); cuda-gdb showed the kernel stuck.
2. The backward scan starts at index `used`, one past the last entry.
3. After `atomicExch(dst + e, DELETION_MARKER)` it copies `dst[e]`, which is now the marker, into the hole, so the moved live edge is lost.
4. **The protocol itself is racy.** A value claimed with `atomicExch` is "in flight" until it is written into the hole. A concurrent block can scan both slots, see only markers, and leave its own hole inside the adjacency. We first fixed 1–3 inside the original kernel; `--verify` then still showed exactly this: right degree, one live edge replaced by a marker.

cuSTINGER's own `verifyEdgeDeletions` only checks that deleted edges are gone, not that live edges survive, which may be why this went unnoticed.

With the replacement, all checks pass: `tiny`, `tiny_del`, `tiny_ins`, `dense`, YouTube 100K/50% with full neighbor-set checks, and compute-sanitizer memcheck on `dense`.

Note that our sweep 2 costs O(degree) per affected vertex. The original was O(degree) per deleted edge (a backward scan for each hole), so measured deletion times are, if anything, better than the original design would give.

## Build and run

```bash
tools/fetch_custinger.sh              # clone cuSTINGER + stx-btree, apply the patch (already done here)
cmake -S . -B build && cmake --build build -j
build/lvcu_custinger <graph> <batch-prefix> <numBatches> [--itr-max K] [--palette-base J] [--verify] [--compare-static]
```

Extra output: `allocated_entries` (capacity of all edge arrays) and `reallocated_vertices` (vertices moved to bigger arrays, over all batches).
